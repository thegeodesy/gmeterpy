"""Stage and publish plot and report files together."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def write_outputs(args, result, paths, report, document, fail):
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
                elif kind == "json":
                    staged.write_text(document + "\n", encoding="utf-8")
                else:
                    _save_figure(args, result, kind, staged)
                outputs.append((staged, path))
            _publish_outputs(outputs, overwrite=args.overwrite)
    except FileExistsError as error:
        fail(f"Output already exists: {error.filename}. Use --overwrite.")
    except (OSError, ValueError) as error:
        fail(f"Cannot write outputs: {error}")


def _save_figure(args, result, kind, staged_plot):
    import matplotlib.pyplot as plt

    if kind == "residuals":
        from gmeterpy.plotting.vgg import residual_plot

        figure = residual_plot(result, args.station, args.style)
        try:
            figure.savefig(
                staged_plot,
                dpi=160 if args.style == "standard" else 300,
                bbox_inches="tight",
            )
        finally:
            plt.close(figure)
        return
    height_limits = args.ylim or (None if args.auto_limits else (0, 1.4))
    figure = result.plot(
        args.station or "",
        h_ref=args.reference_height,
        xlim=args.xlim or (None if args.auto_limits or args.symmetric_x else (-10, 10)),
        ylim=height_limits,
        height_range=height_limits,
        highlight_set=args.highlight_set,
        label_sets=args.show_legend,
        style=args.style,
    )
    try:
        axes = figure.axes[0]
        if args.symmetric_x and args.xlim is None:
            limit = max(map(abs, axes.get_xlim()))
            axes.set_xlim(-limit, limit)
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
        if args.style == "standard":
            figure.savefig(staged_plot)
        else:
            figure.savefig(staged_plot, dpi=300, bbox_inches="tight", pad_inches=0.18)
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
