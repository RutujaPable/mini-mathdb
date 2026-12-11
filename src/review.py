"""Streamlit review-table helpers with per-row checkboxes and bulk actions."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_review_table(items: list[dict[str, Any]], key: str, noun: str) -> list[dict[str, Any]]:
    """Render checkbox selection, evidence, and bulk approval/rejection."""
    if not items:
        st.info(f"No {noun} candidates were generated.")
        return items

    generation_key = f"{key}_generation"
    generation = int(st.session_state.get(generation_key, 0))
    rows = []
    for item in items:
        source_page = item.get("source_page")
        page_label = f"PDF page {source_page}" if source_page is not None else "Not available"
        description = item.get("description") or "No reliable definition found; inspect source context"
        row = {
            "select": bool(item.get("selected", False)),
            "name": item.get("name") if noun == "entity" else item.get("source"),
            "category": item.get("category") if noun == "entity" else item.get("relationship"),
            "description": description if noun == "entity" else item.get("target"),
            "source_page": page_label,
            "status": item.get("status", "pending"),
        }
        if noun == "relationship":
            row["evidence"] = item.get("evidence", "")
        rows.append(row)

    frame = pd.DataFrame(rows)
    if noun == "relationship":
        frame = frame.drop(columns=["evidence"], errors="ignore")
    st.caption("Tick the rows you want, then choose Approve selected or Reject selected.")
    edited = st.data_editor(
        frame,
        key=f"{key}_editor_{generation}",
        hide_index=True,
        width="stretch",
        disabled=["name", "category", "description", "source_page", "status"],
        column_config={
            "select": st.column_config.CheckboxColumn("Select", help="Select this row"),
            "name": st.column_config.TextColumn("Source / name"),
            "category": st.column_config.TextColumn("Category / relationship"),
            "description": st.column_config.TextColumn("Definition / target", width="large"),
            "source_page": st.column_config.TextColumn("Source page", width="small"),
            "status": st.column_config.TextColumn("Review status"),
        },
    )

    if noun == "entity":
        st.markdown("**Source evidence for entity candidates**")
        for index, item in enumerate(items, start=1):
            name = str(item.get("name", "Unnamed concept"))
            source_page = item.get("source_page")
            page_label = f"PDF page {source_page}" if source_page is not None else "Page unavailable (HTML or unknown)"
            definition = str(item.get("description", "")).strip()
            mention = str(item.get("mention_context", "")).strip()
            with st.expander(f"{index}. {name} · {page_label}", expanded=not bool(definition)):
                if definition:
                    st.caption("Definition-like sentence selected as the description")
                    st.write(f'“{definition}”')
                else:
                    st.warning(
                        "No reliable definition sentence was found. The concept is retained as a "
                        "candidate, but its description is intentionally left blank."
                    )
                if mention and mention != definition:
                    st.caption("Source mention (context only, not a definition)")
                    st.write(f'“{mention}”')
                elif not mention and not definition:
                    st.caption("No short source sentence was available for this mention.")

                related_term = str(item.get("related_definition_term", "")).strip()
                related_sentence = str(item.get("related_definition_evidence", "")).strip()
                related_page = item.get("related_definition_page")
                if related_term and related_sentence:
                    related_page_label = (
                        f"PDF page {related_page}" if related_page is not None else "page unavailable"
                    )
                    st.info(
                        f"Related property evidence for ‘{related_term}’ ({related_page_label}). "
                        f"This is not a standalone definition of ‘{name}’."
                    )
                    st.write(f'“{related_sentence}”')

    if noun == "relationship":
        st.markdown("**Evidence from the uploaded document**")
        for index, item in enumerate(items, start=1):
            source = str(item.get("source", "Unknown source"))
            relation = str(item.get("relationship", "relationship"))
            target = str(item.get("target", "Unknown target"))
            evidence = str(item.get("evidence", "")).strip()
            source_page = item.get("source_page")
            page_label = f" · PDF page {source_page}" if source_page is not None else ""
            inferred = item.get("layer") == "inferred"
            prefix = "★ NEW · " if inferred else ""
            with st.expander(f"{index}. {prefix}{source} — {relation} → {target}{page_label}", expanded=inferred):
                if inferred:
                    st.info("Inferred by the software. The document does not state this directly.")
                    st.write(evidence)
                elif item.get("layer") == "lexical":
                    st.caption("From the wording of the term itself.")
                    st.write(evidence)
                elif evidence:
                    st.write(f'“{evidence}”')
                else:
                    st.warning("No supporting sentence was saved for this candidate. Do not approve it.")

    selected_indices = [index for index, selected in enumerate(edited["select"].tolist()) if selected]
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        approve = st.button("Approve selected", key=f"{key}_approve", disabled=not selected_indices)
    with col2:
        reject = st.button("Reject selected", key=f"{key}_reject", disabled=not selected_indices)
    with col3:
        st.caption(f"{len(selected_indices)} selected · {len(items)} total")

    if approve or reject:
        new_status = "approved" if approve else "rejected"
        for index in selected_indices:
            items[index]["status"] = new_status
            items[index]["selected"] = False
        st.session_state[generation_key] = generation + 1
        st.rerun()

    counts = {
        status: sum(item.get("status") == status for item in items)
        for status in ("approved", "rejected", "pending")
    }
    st.caption(
        f"Approved: {counts['approved']} · Rejected: {counts['rejected']} · Pending: {counts['pending']}"
    )
    return items
