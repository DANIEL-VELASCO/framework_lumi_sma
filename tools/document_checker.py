from __future__ import annotations

REQUIRED_DOCS = ["id_verificado", "comprobante_ingresos", "referencias"]


def check_documentation(client_data: dict) -> bool:
    """Returns True if all required documents are present and verified."""
    return all(client_data.get(doc, False) for doc in REQUIRED_DOCS)
