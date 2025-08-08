import numpy as np
import matplotlib.pyplot as plt
from physicsnemo.sym.utils.io.plotter import ValidatorPlotter

class CustomValidatorPlotter(ValidatorPlotter):
    def __init__(self, sample_input, sample_output):
        super().__init__()
        self.sample_input = sample_input  
        self.sample_output = sample_output

    def __call__(self, invar, true_outvar, pred_outvar):
        t_all = invar["x"][:, 0]  # 橫軸統一稱 t
        R_true_all = true_outvar["R"][:, 0]
        k1_true_all = true_outvar["k1"][:, 0]
        k2_true_all = true_outvar["k2"][:, 0]

        R_pred_all = pred_outvar["R"][:, 0]
        k1_pred_all = pred_outvar["k1"][:, 0]
        k2_pred_all = pred_outvar["k2"][:, 0]

        # 計算 R 的誤差
        error_R = R_pred_all - R_true_all
        l2_error_R = np.sqrt(np.mean(error_R**2))          # L2 norm
        sup_error_R = np.max(np.abs(error_R))              # L∞ norm

        # 計算 k1, k2 的 sup norm 與均值誤差
        # 計算 k1, k2 的 sup norm 與均值誤差
        error_k1 = np.abs(k1_pred_all - k1_true_all)
        error_k2 = np.abs(k2_pred_all - k2_true_all)
        sup_error_k1 = np.max(error_k1)
        sup_error_k2 = np.max(error_k2)
        mean_error_k1 = np.mean(error_k2)
        mean_error_k2 = np.mean(error_k1)

        print(f"L2 error (R_pred - R_true): {l2_error_R:.4e}")
        print(f"Sup error (R_pred - R_true): {sup_error_R:.4e}")
        print(f"Sup error (k1_pred - k1_true): {sup_error_k1:.4e}")
        print(f"Mean abs error (k1_pred - k1_true): {mean_error_k1:.4e}")
        print(f"Sup error (k2_pred - k2_true): {sup_error_k2:.4e}")
        print(f"Mean abs error (k2_pred - k2_true): {mean_error_k2:.4e}")

        # 建立三張子圖
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # --- 第一張圖: Sample Data 與 R_true ---
        ax1 = axes[0]
        ax1.plot(t_all, R_true_all, color="black", linewidth=2, label="R_true")
        ax1.scatter(
            self.sample_input[:, 0],
            self.sample_output[:, 0],
            s=5, alpha=0.6, color="red", label="Sample Data",
            rasterized=True
        )
        ax1.set_xlabel("t")
        ax1.set_ylabel("R(t)")
        ax1.set_title("Sample Data vs $R_{\\mathrm{true}}$")
        ax1.legend()
        ax1.grid(True)

        # --- 第二張圖: R_pred 與 R_true 比較 ---
        ax2 = axes[1]
        ax2.plot(t_all, R_true_all, label="R_true", linewidth=2)
        ax2.plot(t_all, R_pred_all, label="R_pred", linestyle="--")
        ax2.set_xlabel("t")
        ax2.set_ylabel("R(t)")
        ax2.set_title("$R_{\\mathrm{pred}}$ vs $R_{\\mathrm{true}}$")
        ax2.legend()
        ax2.grid(True)

        # --- 第三張圖: k1, k2 預測值與理論值比較 ---
        ax3 = axes[2]
        ax3.plot(t_all, k1_pred_all, label="$k_1$ pred")
        ax3.plot(t_all, k2_pred_all, label="$k_2$ pred")
        ax3.plot(t_all, k1_true_all, label="$k_1$ true")
        ax3.plot(t_all, k2_true_all, label="$k_2$ true")
        ax3.set_xlabel("t")
        ax3.set_ylabel("rate constant")
        ax3.set_title("Predicted rate constants $k_1$ and $k_2$")
        ax3.legend()
        ax3.grid(True)

        # 主標題 + 子標題（R誤差）
        fig.suptitle(
            "Comparison of Sample Data, Prediction and Rate Constants",
            fontsize=16, y=0.98
        )
        # fig.text(
        #     0.5, 0.93,
        #     f"$L^2$ error (R): {l2_error_R:.2e}    "
        #     f"$L^\\infty$ error (R): {sup_error_R:.2e}    "
        #     f"$L^\\infty$ error ($k_1$): {sup_error_k1:.2e}    "
        #     f"Mean abs error ($k_1$): {mean_error_k1:.2e}    "
        #     f"$L^\\infty$ error ($k_2$): {sup_error_k2:.2e}    "
        #     f"Mean abs error ($k_2$): {mean_error_k2:.2e}",
        #     ha="center", fontsize=12
        # )

        # 儲存圖片
        fig.savefig("./R_comparison_inverse.png", dpi=300, bbox_inches="tight")

        return [(fig, "R_comparison")]
