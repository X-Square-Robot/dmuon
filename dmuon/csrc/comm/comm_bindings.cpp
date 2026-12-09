// pybind11 bindings of dmuon._comm_cuda (host compiler; see comm_api.h).
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "comm_api.h"

namespace {

cudaStream_t current_stream() { return at::cuda::getCurrentCUDAStream().stream(); }

class PyWindow {
 public:
  explicit PyWindow(std::shared_ptr<dmuon_comm::Window> w) : w_(std::move(w)) {}
  int64_t nbytes() const { return static_cast<int64_t>(dmuon_comm::window_bytes(*w_)); }
  int64_t ptr() const { return static_cast<int64_t>(dmuon_comm::window_ptr(*w_)); }
  // uint8 view of the whole window; keeps the window alive
  torch::Tensor tensor() const {
    auto keep = w_;
    return torch::from_blob(reinterpret_cast<void*>(dmuon_comm::window_ptr(*w_)), {nbytes()}, [keep](void*) {},
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, dmuon_comm::window_device(*w_)));
  }
  std::shared_ptr<dmuon_comm::Window> raw() const { return w_; }

 private:
  std::shared_ptr<dmuon_comm::Window> w_;
};

class PyPoolReduce {
 public:
  explicit PyPoolReduce(std::shared_ptr<dmuon_comm::PoolReduceSet> s) : s_(std::move(s)) {}
  void run(int region, int64_t in_base, bool accumulate, double scale) {
    if (in_base < 0) throw std::runtime_error("pool reduce: negative input base");
    dmuon_comm::pool_reduce_run(*s_, region, static_cast<uint64_t>(in_base), accumulate, static_cast<float>(scale),
                                current_stream());
  }
  int n_regions() const { return dmuon_comm::pool_reduce_n_regions(*s_); }
  int n_tasks(int region) const { return dmuon_comm::pool_reduce_n_tasks(*s_, region); }
  int64_t control_bytes() const { return static_cast<int64_t>(dmuon_comm::pool_reduce_control_bytes(*s_)); }
  int64_t data_bytes() const { return static_cast<int64_t>(dmuon_comm::pool_reduce_data_bytes(*s_)); }

 private:
  std::shared_ptr<dmuon_comm::PoolReduceSet> s_;
};

class PyPoolBcast {
 public:
  explicit PyPoolBcast(std::shared_ptr<dmuon_comm::PoolBcastSet> s) : s_(std::move(s)) {}
  void run(int region, int64_t base) {
    if (base < 0) throw std::runtime_error("pool broadcast: negative base");
    dmuon_comm::pool_bcast_run(*s_, region, static_cast<uint64_t>(base), current_stream());
  }
  int n_tasks(int region) const { return dmuon_comm::pool_bcast_n_tasks(*s_, region); }
  int grid(int region) const { return dmuon_comm::pool_bcast_grid(*s_, region); }

 private:
  std::shared_ptr<dmuon_comm::PoolBcastSet> s_;
};

class PyCtx {
 public:
  PyCtx(int rank, int world_size, int lsa_size, py::bytes unique_id) {
    ctx_ = dmuon_comm::ctx_create(rank, world_size, lsa_size, std::string(unique_id));
  }
  int rank() const { return dmuon_comm::ctx_rank(*ctx_); }
  int world_size() const { return dmuon_comm::ctx_world_size(*ctx_); }
  int lsa_size() const { return dmuon_comm::ctx_lsa_size(*ctx_); }
  int scaleout_size() const { return dmuon_comm::ctx_scaleout_size(*ctx_); }
  void barrier() { dmuon_comm::ctx_async_barrier(*ctx_, current_stream()); }
  void host_barrier() { dmuon_comm::ctx_host_barrier(*ctx_, current_stream()); }
  // f(ok: bool) -> bool, collective over the ranks of this context (called with the GIL taken back). The
  // function is held through a pointer that is never freed: copies and the context's destruction then never touch
  // its reference count, which needs the GIL (interpreter shutdown may no longer give it).
  void set_agree(py::function f) {
    auto* fn = new py::function(std::move(f));
    dmuon_comm::ctx_set_agree(*ctx_, [fn](bool ok) {
      py::gil_scoped_acquire gil;
      return (*fn)(ok).cast<bool>();
    });
  }
  PyWindow alloc_window(int64_t nbytes) {
    if (nbytes <= 0) throw std::runtime_error("alloc_window: non-positive size");
    return PyWindow(dmuon_comm::window_alloc(ctx_, static_cast<size_t>(nbytes), current_stream()));
  }
  // regions[r][i] = (in_off, valid_bytes, out_off, owner)
  PyPoolReduce create_pool_reduce(const PyWindow& in, const PyWindow& out,
                                  const std::vector<std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>>& regions,
                                  int reduce_slots) {
    std::vector<std::vector<dmuon_comm::PoolSegSpec>> rs;
    for (const auto& r : regions) {
      std::vector<dmuon_comm::PoolSegSpec> v;
      for (const auto& q : r) {
        const int64_t in_off = std::get<0>(q), valid = std::get<1>(q), out_off = std::get<2>(q), owner = std::get<3>(q);
        if (in_off < 0 || valid <= 0 || out_off < 0 || owner < 0)
          throw std::runtime_error("pool reduce segment: negative offset/owner or non-positive length");
        v.push_back(dmuon_comm::PoolSegSpec{static_cast<uint64_t>(in_off), static_cast<uint64_t>(valid),
                                            static_cast<uint64_t>(out_off), static_cast<int>(owner)});
      }
      rs.push_back(std::move(v));
    }
    return PyPoolReduce(dmuon_comm::pool_reduce_create(ctx_, in.raw(), out.raw(), rs, current_stream(), reduce_slots));
  }
  // regions[r][i] = (off, bytes, owner)
  PyPoolBcast create_pool_bcast(const PyWindow& win,
                                const std::vector<std::vector<std::tuple<int64_t, int64_t, int64_t>>>& regions,
                                bool lsa_only) {
    std::vector<std::vector<dmuon_comm::PoolBcSegSpec>> rs;
    for (const auto& r : regions) {
      std::vector<dmuon_comm::PoolBcSegSpec> v;
      for (const auto& q : r) {
        const int64_t off = std::get<0>(q), bytes = std::get<1>(q), owner = std::get<2>(q);
        if (off < 0 || bytes <= 0 || owner < 0)
          throw std::runtime_error("pool broadcast segment: negative offset/owner or non-positive length");
        v.push_back(dmuon_comm::PoolBcSegSpec{static_cast<uint64_t>(off), static_cast<uint64_t>(bytes),
                                              static_cast<int>(owner)});
      }
      rs.push_back(std::move(v));
    }
    return PyPoolBcast(dmuon_comm::pool_bcast_create(ctx_, win.raw(), rs, current_stream(), lsa_only));
  }

 private:
  std::shared_ptr<dmuon_comm::Ctx> ctx_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("get_unique_id", []() { return py::bytes(dmuon_comm::get_unique_id()); });
  m.def("unique_id_size", &dmuon_comm::unique_id_size);
  py::class_<PyWindow>(m, "Window")
      .def_property_readonly("nbytes", &PyWindow::nbytes)
      .def_property_readonly("ptr", &PyWindow::ptr)
      .def("tensor", &PyWindow::tensor, "uint8 CUDA tensor over the whole window");
  py::class_<PyPoolReduce>(m, "PoolReduce")
      .def("run", &PyPoolReduce::run, "region, input base, accumulate, scale (current stream)")
      .def_property_readonly("n_regions", &PyPoolReduce::n_regions)
      .def("n_tasks", &PyPoolReduce::n_tasks)
      .def_property_readonly("control_bytes", &PyPoolReduce::control_bytes)
      .def_property_readonly("data_bytes", &PyPoolReduce::data_bytes);
  py::class_<PyPoolBcast>(m, "PoolBcast")
      .def("run", &PyPoolBcast::run, "region, slot base (current stream)")
      .def("n_tasks", &PyPoolBcast::n_tasks)
      .def("grid", &PyPoolBcast::grid);
  py::class_<PyCtx>(m, "Ctx")
      .def(py::init<int, int, int, py::bytes>())
      .def_property_readonly("rank", &PyCtx::rank)
      .def_property_readonly("world_size", &PyCtx::world_size)
      .def_property_readonly("lsa_size", &PyCtx::lsa_size)
      .def_property_readonly("scaleout_size", &PyCtx::scaleout_size)
      .def("barrier", &PyCtx::barrier)
      .def("host_barrier", &PyCtx::host_barrier)
      .def("set_agree", &PyCtx::set_agree)
      .def("alloc_window", &PyCtx::alloc_window)
      .def("create_pool_reduce", &PyCtx::create_pool_reduce, py::arg("in"), py::arg("out"), py::arg("regions"),
           py::arg("reduce_slots") = 0)
      .def("create_pool_bcast", &PyCtx::create_pool_bcast, py::arg("win"), py::arg("regions"),
           py::arg("lsa_only") = false);
}
