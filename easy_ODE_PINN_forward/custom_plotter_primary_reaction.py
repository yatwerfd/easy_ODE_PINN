import numpy as np
import scipy.interpolate
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from physicsnemo.sym.utils.io.plotter import ValidatorPlotter

class CustomValidatorPlotter(ValidatorPlotter):
    def __init__(self):
        super().__init__()
    def __call__(self, invar, true_outvar, pred_outvar):
        x_all = invar["x"][:, 0]
        R_true_all = true_outvar["R"][:, 0]
        R_pred_all = pred_outvar["R"][:, 0]

        # 計算誤差
        error = R_pred_all - R_true_all
        l2_error = np.sqrt(np.mean(error**2))          # L2 norm
        sup_error = np.max(np.abs(error))              # L∞ norm

        print(f"L2 error (R_pred - R_true): {l2_error:.4e}")
        print(f"Sup error (R_pred - R_true): {sup_error:.4e}")

        # 繪圖
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x_all, R_true_all, label="R_true", linewidth=2)
        ax.plot(x_all, R_pred_all, label="R_pred", linestyle="--")
        ax.set_xlabel("x")
        ax.set_ylabel("R(x)")

        # 主標題
        fig.suptitle("Comparison of $R_{\\mathrm{pred}}$ and $R_{\\mathrm{true}}$", fontsize=16)

        # 子標題：誤差
        ax.set_title(
            f"$L^2$ error: {l2_error:.2e}     "
            f"$L^\\infty$ error: {sup_error:.2e}",
            fontsize=12
        )
        ax.legend()
        ax.grid(True)

        # 儲存成圖片
        fig.savefig("./R_comparison.png", dpi=300, bbox_inches="tight")

        return [(fig, "R_comparison")]

        