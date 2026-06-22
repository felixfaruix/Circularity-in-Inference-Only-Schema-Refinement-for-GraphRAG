# Loads, validates, edits, and serializes the LinkML schema object. See docs/main.md sections 3.2 and 3.3.
from __future__ import annotations

from pathlib import Path

from linkml_runtime.dumpers.yaml_dumper import YAMLDumper
from linkml_runtime.linkml_model.meta import ClassDefinition, SlotDefinition
from linkml_runtime.utils.schemaview import SchemaView


def load_schema(path: str | Path) -> SchemaView:
    """Load one LinkML schema through SchemaView."""
    return SchemaView(str(path))


def validate_schema(path: str | Path) -> None:
    """Validate that relation domains and ranges resolve."""
    view = load_schema(path)
    class_names = set(view.all_classes())
    default_range = getattr(view.schema, "default_range", None)
    for slot_name, slot in view.all_slots().items():
        if slot.domain is not None and slot.domain not in class_names:
            raise ValueError(f"relation {slot_name} has an unknown domain class {slot.domain}")
        if slot.range is not None and slot.range not in class_names and slot.range != default_range:
            raise ValueError(f"relation {slot_name} has an unknown range class {slot.range}")


def render_schema_for_prompt(view: SchemaView) -> str:
    """Return compact class and relation signatures for agent prompts."""
    class_names = sorted(view.all_classes())
    relations = []
    for slot_name, slot in sorted(view.all_slots().items()):
        relations.append(f"{slot.domain or 'any'} {slot_name} {slot.range or 'any'}")
    relation_block = "\n".join(relations) if relations else "none"
    return "Classes:\n" + "\n".join(class_names) + "\n\nRelations:\n" + relation_block


def add_entity_class(view: SchemaView, class_name: str, description: str = "", parent_class: str | None = None) -> SchemaView:
    """Add one entity class and return the mutated view."""
    classes = view.all_classes()
    if class_name in classes:
        raise ValueError(f"class {class_name} already exists")
    if parent_class and parent_class not in classes:
        raise ValueError(f"class {class_name} references an unknown parent class {parent_class}")
    view.add_class(ClassDefinition(name=class_name, description=description, is_a=parent_class))
    return view


def add_relation(view: SchemaView, relation_name: str, subject_class: str, object_class: str, description: str = "") -> SchemaView:
    """Add one relation slot with existing subject and object classes."""
    classes = view.all_classes()
    if relation_name in view.all_slots():
        raise ValueError(f"relation {relation_name} already exists")
    if subject_class not in classes or object_class not in classes:
        raise ValueError(f"relation {relation_name} references an unknown class")
    view.add_slot(SlotDefinition(name=relation_name, domain=subject_class, range=object_class, description=description))
    return view


def generalize_entity_class(view: SchemaView, class_name: str, parent_class: str) -> SchemaView:
    """Set an existing class parent to another existing class."""
    classes = view.all_classes()
    if class_name not in classes or parent_class not in classes:
        raise ValueError("generalize references an unknown class")
    view.schema.classes[class_name].is_a = parent_class
    return view


def generalize_relation_signature(view: SchemaView, relation_name: str, new_subject_class: str, new_object_class: str) -> SchemaView:
    """Widen an existing relation slot domain and range to existing classes."""
    classes = view.all_classes()
    if relation_name not in view.all_slots():
        raise ValueError(f"relation {relation_name} does not exist")
    if new_subject_class not in classes or new_object_class not in classes:
        raise ValueError("generalize references an unknown class")
    view.schema.slots[relation_name].domain = new_subject_class
    view.schema.slots[relation_name].range = new_object_class
    return view


def merge_entity_classes(view: SchemaView, source_class: str, target_class: str) -> SchemaView:
    """Repoint relation signatures from source to target while keeping source class in place."""
    classes = view.all_classes()
    if source_class not in classes or target_class not in classes:
        raise ValueError("merge references an unknown class")
    for slot in view.schema.slots.values():
        if slot.domain == source_class:
            slot.domain = target_class
        if slot.range == source_class:
            slot.range = target_class
    return view


def serialize_schema(view: SchemaView, path: str | Path) -> None:
    """Write one mutated schema to LinkML YAML."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    YAMLDumper().dump(view.schema, str(output_path))


def apply_edit(view: SchemaView, proposal: dict[str, object]) -> SchemaView:
    """Apply one accepted edit proposal to the schema view."""
    kind = str(proposal["edit_kind"])
    if kind == "add_entity_class":
        parent = proposal.get("parent_class")
        return add_entity_class(view, str(proposal["entity_class"]), str(proposal.get("rationale") or "Refiner authored class."), str(parent) if parent else None)
    if kind == "add_relation_type":
        return add_relation(view, str(proposal["relation"]), str(proposal["subject_type"]), str(proposal["object_type"]), str(proposal.get("rationale") or "Refiner authored relation."))
    if kind == "generalize_entity_class":
        return generalize_entity_class(view, str(proposal["entity_class"]), str(proposal["parent_class"]))
    if kind == "generalize_relation_signature":
        return generalize_relation_signature(view, str(proposal["relation"]), str(proposal["subject_type"]), str(proposal["object_type"]))
    if kind == "merge_entity_classes":
        return merge_entity_classes(view, str(proposal["source_class"]), str(proposal["target_class"]))
    raise ValueError(f"unknown edit kind {kind}")
