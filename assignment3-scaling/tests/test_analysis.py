from pathlib import Path

from cs336_scaling.analysis import fit_power_law, plot_scaling_curve, predict_power_law


def test_fit_power_law_and_predict():
    fit = fit_power_law([1.0, 2.0, 4.0, 8.0], [8.0, 4.0, 2.0, 1.0])
    prediction = predict_power_law(16.0, fit["coefficient"], fit["exponent"])
    assert fit["exponent"] < 0
    assert prediction > 0


def test_plot_scaling_curve(tmp_path: Path):
    output = plot_scaling_curve(
        [1.0, 2.0, 4.0],
        [4.0, 2.0, 1.0],
        output_path=tmp_path / "curve.png",
        title="Scaling",
        xlabel="x",
        ylabel="y",
    )
    assert output.exists()
