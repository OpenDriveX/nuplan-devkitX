from dataclasses import dataclass

from bokeh.models.callbacks import CustomJS


@dataclass(frozen=True)
class HistogramTabLoadingJSCode:
    """JS when loading in the histogram tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const target = (cb_obj && cb_obj.origin) ? cb_obj.origin : cb_obj;
                if (target) target.tags = [window.outerWidth, window.outerHeight];
                const loading = document.getElementById('histogram-loading');
                if (loading) loading.style.visibility = 'visible';
                const plotSection = document.getElementById('histogram-plot-section');
                if (plotSection) plotSection.style.visibility = 'hidden';
                const form = document.getElementById('histogram-setting-form');
                if (form) form.style.display = 'none';
            """,
        )


@dataclass(frozen=True)
class HistogramTabUpdateWindowsSizeJSCode:
    """JS when updating window size in the histogram tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const target = (cb_obj && cb_obj.origin) ? cb_obj.origin : cb_obj;
                if (target) target.tags = [window.outerWidth, window.outerHeight];
            """,
        )


@dataclass(frozen=True)
class HistogramTabLoadingEndJSCode:
    """JS when loading simulation is done in the histogram tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const loading = document.getElementById('histogram-loading');
                if (loading) loading.style.visibility = 'hidden';
                const plotSection = document.getElementById('histogram-plot-section');
                if (plotSection) plotSection.style.visibility = 'visible';
                const overlay = document.getElementById('overlay');
                if (overlay) overlay.style.display = 'none';
            """,
        )
