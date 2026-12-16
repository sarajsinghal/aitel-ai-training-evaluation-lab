from __future__ import annotations
import json
from jsonschema import Draft202012Validator
def validate_json_schema(instance_text:str,schema_text:str)->list[str]:
    try: instance=json.loads(instance_text)
    except json.JSONDecodeError as e: return [f"Invalid JSON instance: {e}"]
    try: schema=json.loads(schema_text)
    except json.JSONDecodeError as e: return [f"Invalid JSON Schema: {e}"]
    try:
        Draft202012Validator.check_schema(schema)
        return [e.message for e in Draft202012Validator(schema).iter_errors(instance)]
    except Exception as e:
        return [f"Invalid JSON Schema: {e.message if hasattr(e, 'message') else str(e)}"]
