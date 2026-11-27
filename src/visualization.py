"""Static report plotting functions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_eda_figures(frame: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Save applicable distribution/correlation figures; missing fields are skipped."""
    directory = Path(output_dir); directory.mkdir(parents=True, exist_ok=True); paths = []
    numeric = frame.select_dtypes(include="number")
    if not numeric.empty:
        fig, ax = plt.subplots(figsize=(9, 6)); corr = numeric.corr()
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.index)), corr.index); fig.colorbar(image, ax=ax)
        ax.set_title("Sleep and lifestyle feature correlations"); fig.tight_layout()
        path = directory / "correlation_heatmap.png"; fig.savefig(path, dpi=140); plt.close(fig); paths.append(path)
    for col in ("sleep_duration", "quality_of_sleep"):
        if col in frame:
            fig, ax = plt.subplots(figsize=(7, 4)); ax.hist(frame[col].dropna(), bins=20, color="#547963", alpha=.85)
            ax.set_title(col.replace("_", " ").title()); fig.tight_layout()
            path = directory / f"{col}_distribution.png"; fig.savefig(path, dpi=140); plt.close(fig); paths.append(path)
    if {"stress_level", "quality_of_sleep"}.issubset(frame.columns):
        fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(frame["stress_level"], frame["quality_of_sleep"], alpha=.6)
        ax.set(xlabel="Stress level", ylabel="Quality of sleep", title="Stress vs sleep quality")
        fig.tight_layout(); path=directory/"stress_vs_quality.png"; fig.savefig(path,dpi=140); plt.close(fig); paths.append(path)
    return paths
