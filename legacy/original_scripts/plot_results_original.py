import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/vgib_cifar/metrics_label_scaling_and_ablations.csv")

# Label-scaling curve
plt.figure(figsize=(6,4))
for col,name in [
    ("data_first_test_acc","Data-first"),
    ("geom_first_test_acc","Geometry-first"),
    ("no_smooth_test_acc","Ablation: no smoothness"),
    ("no_dim_test_acc","Ablation: no intrinsic dim"),
]:
    plt.plot(df["n_labeled"], df[col], marker="o", label=name)
plt.xlabel("Number of labeled samples")
plt.ylabel("Test accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("results/vgib_cifar/label_scaling_curve.png", dpi=300)

# Ablation bar plot at highest fraction
df_last = df.sort_values("n_labeled").iloc[-1]
plt.figure(figsize=(5,3))
plt.bar(
    ["Data-first", "No smooth", "No dim", "Full LL"],
    [
        df_last["data_first_test_acc"],
        df_last["no_smooth_test_acc"],
        df_last["no_dim_test_acc"],
        df_last["geom_first_test_acc"],
    ],
)
plt.ylabel("Test accuracy")
plt.tight_layout()
plt.savefig("results/vgib_cifar/ablation_bar.png", dpi=300)