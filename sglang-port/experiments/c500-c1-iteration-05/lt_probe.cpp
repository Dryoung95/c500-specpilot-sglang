#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <mcblasLt.h>
#include <array>
#include <vector>
#include <string>

static void check(mcblasStatus_t status) {
    TORCH_CHECK(status == MCBLAS_STATUS_SUCCESS, "mcblasLt status ", int(status));
}

class Plan {
    mcblasLtHandle_t handle = nullptr;
    mcblasLtMatmulDesc_t desc = nullptr;
    mcblasLtMatmulPreference_t pref = nullptr;
    std::array<mcblasLtMatrixLayout_t, 3> layout{};
    std::vector<mcblasLtMatmulHeuristicResult_t> algorithms;
    std::vector<std::string> labels;
    torch::Tensor workspace;

public:
    Plan(int64_t m, int64_t n, int64_t k, const torch::Tensor& like) {
        try {
            check(mcblasLtCreate(&handle));
            check(mcblasLtMatmulDescCreate(&desc, MCBLAS_COMPUTE_32F, MACA_R_32F));
            mcblasOperation_t trans = MCBLAS_OP_T;
            check(mcblasLtMatmulDescSetAttribute(desc, MCBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
            check(mcblasLtMatrixLayoutCreate(&layout[0], MACA_R_16BF, k, n, k));
            check(mcblasLtMatrixLayoutCreate(&layout[1], MACA_R_16BF, k, m, k));
            check(mcblasLtMatrixLayoutCreate(&layout[2], MACA_R_16BF, n, m, n));
            check(mcblasLtMatmulPreferenceCreate(&pref));
            size_t bytes = 32 << 20;
            check(mcblasLtMatmulPreferenceSetAttribute(pref, MCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
            algorithms.resize(16);
            int count = 0;
            check(mcblasLtMatmulAlgoGetHeuristic(handle, desc, layout[0], layout[1], layout[2], layout[2],
                                                pref, algorithms.size(), algorithms.data(), &count));
            algorithms.resize(count);
            for (int i = 0; i < count; ++i)
                labels.push_back("heuristic-" + std::to_string(i));
            std::array<int, 128> ids{};
            int nids = 0;
            auto ids_status = mcblasLtMatmulAlgoGetIds(handle, MCBLAS_COMPUTE_32F, MACA_R_32F,
                MACA_R_16BF, MACA_R_16BF, MACA_R_16BF, MACA_R_16BF, ids.size(), ids.data(), &nids);
            if (ids_status == MCBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < nids; ++i) {
                    mcblasLtMatmulAlgo_t algo{};
                    if (mcblasLtMatmulAlgoInit(handle, MCBLAS_COMPUTE_32F, MACA_R_32F,
                        MACA_R_16BF, MACA_R_16BF, MACA_R_16BF, MACA_R_16BF, ids[i], &algo)
                        != MCBLAS_STATUS_SUCCESS) continue;
                    mcblasLtMatmulHeuristicResult_t result{};
                    if (mcblasLtMatmulAlgoCheck(handle, desc, layout[0], layout[1], layout[2],
                        layout[2], &algo, &result) == MCBLAS_STATUS_SUCCESS
                        && result.state == MCBLAS_STATUS_SUCCESS && result.workspaceSize <= bytes) {
                        result.algo = algo;
                        algorithms.push_back(result);
                        labels.push_back("explicit-" + std::to_string(ids[i]));
                    }
                }
            }
            workspace = torch::empty({static_cast<int64_t>(bytes)}, like.options().dtype(torch::kUInt8));
        } catch (...) {
            release();
            throw;
        }
    }

    ~Plan() { release(); }
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    void release() {
        for (auto entry : layout) if (entry) mcblasLtMatrixLayoutDestroy(entry);
        if (pref) mcblasLtMatmulPreferenceDestroy(pref);
        if (desc) mcblasLtMatmulDescDestroy(desc);
        if (handle) mcblasLtDestroy(handle);
    }

    int size() const { return algorithms.size(); }
    std::string label(int index) const { return labels.at(index); }

    void run(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor out, int index) {
        const auto& choice = algorithms.at(index);
        check(choice.state);
        float alpha = 1.0f, beta = 0.0f;
        auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        check(mcblasLtMatmul(handle, desc, &alpha, w.data_ptr(), layout[0], x.data_ptr(), layout[1],
                             &beta, out.data_ptr(), layout[2], out.data_ptr(), layout[2],
                             &choice.algo, workspace.data_ptr(), workspace.numel(),
                             reinterpret_cast<mcStream_t>(stream)));
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Plan>(m, "Plan")
        .def(pybind11::init<int64_t, int64_t, int64_t, const torch::Tensor&>())
        .def("size", &Plan::size)
        .def("label", &Plan::label)
        .def("run", &Plan::run);
}
