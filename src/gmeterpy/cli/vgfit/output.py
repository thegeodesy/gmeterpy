"""Render JSON and publish plot and report files together."""

import json
import sys
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def resolve_output_paths(
    args, input_path: Path | None, station: str
) -> tuple[dict[str, Path], bool]:
    """Resolve destinations and check the effective overwrite policy."""
    if (args.input is not None or input_path is None) and (
        "/" in station or "\\" in station
    ):
        raise ValueError(
            "Station names used in filenames cannot contain path separators"
        )
    stem = station if input_path is None else input_path.stem
    stem = f"{stem}_vgg_fit" if stem else "vgg_fit"
    if args.check or args.summary_only:
        return {}, args.overwrite
    overwrite = args.overwrite
    paths = {}
    if args.input is not None:
        # v0.0.3 replaces the two station files on repeat runs.
        paths["plot"] = args.output_dir / f"{station}_all.{args.format}"
        paths["report"] = args.output_dir / f"vg_{station}_fit_all.txt"
        if not args.residuals and args.format == "png":
            overwrite = True
    else:
        paths["plot"] = args.output_dir / f"{stem}.{args.format}"
        paths["report"] = args.output_dir / f"{stem}.txt"
    if args.residuals:
        paths["residuals"] = args.output_dir / f"{stem}_residuals.{args.format}"
    output_paths = list(paths.values())
    if args.level_covariance and any(
        path.resolve() == args.level_covariance.resolve() for path in output_paths
    ):
        raise ValueError("An output path points to the covariance file")
    if input_path is not None:
        source_path = input_path.resolve()
        if any(path.resolve() == source_path for path in output_paths):
            raise ValueError(f"An output path points to the input file {args.file}")
    existing = [path for path in output_paths if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise ValueError(
            "Output already exists. Use --overwrite or a different output directory. "
            + ", ".join(map(str, existing))
        )
    for path in existing:
        if path.is_dir():
            raise ValueError(f"Output path is a directory: {path}")
    return paths, overwrite


def write_outputs(args, result, paths, report, fail, *, overwrite):
    """Render only requested artifacts before publishing any of them."""
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        fail(f"Cannot create output directory: {error}")
    try:
        with TemporaryDirectory(dir=args.output_dir, prefix=".vgfit-") as directory:
            outputs = []
            for kind, path in paths.items():
                staged = Path(directory) / (kind + path.suffix)
                if kind == "report":
                    report(staged)
                else:
                    _save_figure(args, result, kind, staged)
                outputs.append((staged, path))
            _publish_outputs(outputs, overwrite=overwrite)
    except FileExistsError as error:
        fail(f"Output already exists: {error.filename}. Use --overwrite.")
    except (OSError, ValueError) as error:
        fail(f"Cannot write outputs: {error}")


def _save_figure(args, result, kind, staged_plot):
    import matplotlib.pyplot as plt

    if kind == "residuals":
        from gmeterpy.plotting.vgg import residual_plot

        figure = residual_plot(result, args.station)
        try:
            figure.savefig(
                staged_plot,
                dpi=300,
                bbox_inches="tight",
            )
        finally:
            plt.close(figure)
        return
    height_limits = args.ylim or (None if args.auto_limits else (0, 1.4))
    figure = result.plot(
        args.station or "",
        h_ref=args.reference_height,
        xlim=args.xlim or (None if args.auto_limits else (-10, 10)),
        ylim=height_limits,
        height_range=height_limits,
        label_sets=args.legend,
    )
    try:
        axes = figure.axes[0]
        xmin, xmax = axes.get_xlim()
        ymin, ymax = axes.get_ylim()
        clipped = sum(
            not (xmin <= x <= xmax and ymin <= y <= ymax)
            for line in axes.lines
            if line.get_marker() != "None"
            for x, y in line.get_xydata()
        )
        if clipped and not args.quiet:
            print(
                f"Warning: {clipped} observation(s) outside plot limits. "
                "Use --auto-limits or widen the limits.",
                file=sys.stderr,
            )
        figure.savefig(staged_plot, dpi=300)
    finally:
        plt.close(figure)


def _publish_outputs(outputs: list[tuple[Path, Path]], *, overwrite: bool) -> None:
    """Move completed files into place, reserving destinations when needed."""
    reserved = []
    try:
        if not overwrite:
            for _, path in outputs:
                path.touch(exist_ok=False)
                reserved.append(path)
        for staged, path in outputs:
            staged.replace(path)
    except OSError:
        for path in reserved:
            path.unlink(missing_ok=True)
        raise


def _clean(value):
    """Convert NumPy scalars and missing diagnostic values to strict JSON."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or (isinstance(value, float) and not isfinite(value)):
        return None
    return value


def render_json(review, source, station, outputs):
    result = review.result
    predictions = review.predictions
    omissions = review.omissions
    model = result.fitted_model
    payload = {
        "source": source,
        "station": station,
        "degree": model.degree,
        "units": {"height": "m", "gravity": "uGal", "gradient": "uGal/m"},
        "coefficients": model.coefficients.tolist(),
        "covariance": model.covariance.tolist(),
        "coefficient_standard_uncertainties": review.coefficient_uncertainties,
        "provenance": review.provenance,
        "reference_gradient": review.reference_gradient,
        "gradients": review.gradients,
        "mean_gradients": review.mean_gradients,
        "set_summary": review.set_summary,
        "height_range_m": result.fitted_height_range,
        "ties": result.number_of_ties,
        "sets": result.observations.set_id.nunique(),
        "independent_differences": len(result.observations)
        - result.observations.set_id.nunique(),
        "residual_sd_ugal": result.residual_sd_ugal,
        "design": {
            "rank": int(result.regression.model.rank),
            "condition_number": result.regression.condition_number,
            "scaled_condition_number": result.scaled_condition,
        },
        "residual_df": int(result.degrees_of_freedom),
        "excluded_sets": result.excluded_set_ids,
        "transfers": predictions.to_dict("records") if predictions is not None else [],
        "leave_one_set_out": omissions.to_dict("records")
        if omissions is not None
        else [],
        "comparison": review.comparison,
        "outputs": [str(path) for path in outputs],
    }
    if result.weighted:
        payload["reduced_chi_square"] = (
            result.regression.ssr / result.degrees_of_freedom
        )
    if review.inspection is not None:
        payload["inspection"] = review.inspection
    return json.dumps(_clean(payload), allow_nan=False, indent=2)
