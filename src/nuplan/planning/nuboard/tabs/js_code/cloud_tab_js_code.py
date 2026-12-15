from dataclasses import dataclass

from bokeh.models import ColumnDataSource, CustomJS, TextInput


@dataclass(frozen=True)
class S3TabLoadingJSCode:
    """JS code when loading."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get a custom js function."""
        return CustomJS(
            args={},
            code="""
                 const overlay = document.getElementById('overlay');
                 if (overlay) overlay.style.display = 'block';
                 const form = document.getElementById('cloud-input-form');
                 if (form) form.style.display = 'none';
                 const loading = document.getElementById('cloud-modal-loading');
                 if (loading) loading.style.visibility = 'visible';
                 """,
        )


@dataclass(frozen=True)
class S3TabDataTableUpdateJSCode:
    """JS code when updated data table."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get a custom js function."""
        return CustomJS(
            args={},
            code="""
                 const loading = document.getElementById('cloud-modal-loading');
                 if (loading) loading.style.visibility = 'hidden';
                 const overlay = document.getElementById('overlay');
                 if (overlay) overlay.style.display = 'none';
                 """,
        )


@dataclass(frozen=True)
class S3TabDownloadUpdateJSCode:
    """JS code when downloading finishes."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get a custom js function."""
        return CustomJS(
            args={},
            code="""
                 if (cb_obj.label == 'Download') {
                    const loading = document.getElementById('cloud-modal-loading');
                    if (loading) loading.style.visibility = 'hidden';
                    const overlay = document.getElementById('overlay');
                    if (overlay) overlay.style.display = 'none';
                 }
                 """,
        )


@dataclass(frozen=True)
class S3TabContentDataSourceOnSelected:
    """JS code when any data table is selected by users."""

    @classmethod
    def get_js_code(cls, selected_column: TextInput, selected_row: TextInput) -> CustomJS:
        """
        Get a custom js function.
        :param selected_column: Selected column text input.
        :param selected_row: Selected row text input.
        """
        return CustomJS(
            args=dict(selected_column=selected_column, selected_row=selected_row),
            code="""
            let canvas = null;
            for (const host of document.querySelectorAll('[data-root-id] > *')) {
                if (host.shadowRoot) {
                    if (host.classList.contains('s3-data-table')) {
                        const found = host.shadowRoot.querySelector('.grid-canvas');
                        if (found) {
                            canvas = found;
                            break;
                        }
                    }
                    const nested = host.shadowRoot.querySelector('.s3-data-table .grid-canvas');
                    if (nested) {
                        canvas = nested;
                        break;
                    }
                }
            }
            if (!canvas) {
                const directHost = document.querySelector('.s3-data-table');
                if (directHost && directHost.shadowRoot) {
                    canvas = directHost.shadowRoot.querySelector('.grid-canvas');
                }
            }
            if (!canvas) {
                canvas = document.querySelector('.s3-data-table .grid-canvas');
            }
            let row = '';
            let column = '';
            if (canvas) {
                const rows = canvas.children;
                for (let i = 0; i < rows.length; i++) {
                    if (rows[i].classList.contains('active') || rows[i].classList.contains('selected') || rows[i].outerHTML.includes('active')) {
                        row = i;
                        const cells = rows[i].children;
                        for (let j = 0; j < cells.length; j++) {
                            if (cells[j].classList.contains('active') || cells[j].classList.contains('selected') || cells[j].outerHTML.includes('active')) {
                                column = j;
                            }
                        }
                    }
                }
            }
            selected_column.value = String(column);
            selected_row.value = String(row);
        """,
        )


@dataclass(frozen=True)
class S3TabContentDataSourceOnSelectedLoadingJSCode:
    """JS code about loading when data table selection happens."""

    @classmethod
    def get_js_code(cls, source: ColumnDataSource, selected_column: TextInput) -> CustomJS:
        """
        Get a custom js function.
        :param source: Data source.
        :param selected_column: Selected column text input.
        """
        return CustomJS(
            args=dict(source=source, selected_column=selected_column),
            code="""
                         if (selected_column.value === '0' && source.data['object'] && source.data['object'].length > 0 && source.data['object'][0] != '-') {
                                 const overlay = document.getElementById('overlay');
                                 if (overlay) overlay.style.display = 'block';
                                 const form = document.getElementById('cloud-input-form');
                                 if (form) form.style.display = 'none';
                                 const loading = document.getElementById('cloud-modal-loading');
                                 if (loading) loading.style.visibility = 'visible';
                         }
                         """,
        )
