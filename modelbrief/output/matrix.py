import html


def render_matrix(labels, cells, *, positive_index=None, cell_ids=None):
    """Render a confusion matrix from escaped cell content and raw class labels."""
    headings = "".join(f'<th scope="col">{html.escape(str(label))}</th>' for label in labels)
    rows = []
    for row_index, (label, row) in enumerate(zip(labels, cells)):
        columns = []
        for column_index, value in enumerate(row):
            match = row_index == column_index
            style = "matrix-match" if match else "matrix-error"
            if positive_index is not None:
                outcome = "True" if match else "False"
                predicted = "positives" if column_index == positive_index else "negatives"
                description = f"{outcome} {predicted}"
            else:
                description = "Correct" if match else "Misclassified"
            cell_id = f' id="{cell_ids[row_index][column_index]}"' if cell_ids else ""
            columns.append(f'<td class="{style}"><strong{cell_id}>{value}</strong><span>{description}</span></td>')
        rows.append(f'<tr><th scope="row">{html.escape(str(label))}</th>{"".join(columns)}</tr>')
    return (
        '<div class="table-wrap"><table class="matrix-table"><thead><tr><th scope="col">Actual / predicted</th>'
        f'{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )
