"""
Adversarial tests for scheduler.py critical paths.

Goal: FIND BUGS, not confirm correctness. Every test tries to BREAK the code.
Tests the pure functions that don't require subprocess/network/GPU.
"""

import hashlib
import json
import os
import tempfile
import pytest

# Import directly from scheduler - config.yaml exists in the project
# Pure functions don't depend on subprocess or network
import sys
sys.path.insert(0, str(__file__.rsplit("/", 2)[0]))

from scheduler import (
    _count_refs,
    _find_circular_definitions,
    _flatten_tool_schemas,
    _strip_refs,
    convert_tool_calls,
    MODELS,
    compute_sha256,
    verify_model_integrity,
)


class TestCountRefs:
    """Adversarial tests for _count_refs."""

    def test_empty_dict(self):
        """Empty dict should return 0."""
        assert _count_refs({}) == 0

    def test_empty_list(self):
        """Empty list should return 0."""
        assert _count_refs([]) == 0

    def test_single_ref(self):
        """Single $ref should return 1."""
        assert _count_refs({"$ref": "#/$defs/Foo"}) == 1

    def test_nested_refs(self):
        """Nested $refs should be counted recursively."""
        obj = {
            "properties": {
                "a": {"$ref": "#/$defs/A"},
                "b": {"items": {"$ref": "#/$defs/B"}},
            }
        }
        assert _count_refs(obj) == 2

    def test_ref_in_list(self):
        """$refs in list items should be counted."""
        obj = {"items": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]}
        assert _count_refs(obj) == 2

    def test_ref_with_other_props(self):
        """$ref coexisting with other properties should still be counted."""
        obj = {"$ref": "#/$defs/A", "description": "test"}
        assert _count_refs(obj) == 1

    def test_no_ref_key(self):
        """Objects without $ref should return 0."""
        obj = {"type": "object", "properties": {"a": {"type": "string"}}}
        assert _count_refs(obj) == 0

    def test_deeply_nested(self):
        """Deeply nested structure should count all $refs."""
        obj = {"a": {"b": {"c": {"$ref": "#/$defs/Deep"}}}}
        assert _count_refs(obj) == 1

    def test_ref_value_is_not_string(self):
        """Edge case: $ref value is not a string — should still count."""
        obj = {"$ref": 123}
        assert _count_refs(obj) == 1

    def test_mixed_structure(self):
        """Complex mixed dict/list structure."""
        obj = {
            "allOf": [
                {"$ref": "#/$defs/A"},
                {"properties": {"nested": {"$ref": "#/$defs/B"}}},
            ],
            "oneOf": [{"type": "string"}],
        }
        assert _count_refs(obj) == 2


class TestFindCircularDefinitions:
    """Adversarial tests for _find_circular_definitions."""

    def test_no_circular(self):
        """Non-circular definitions should return empty set."""
        defs = {
            "A": {"properties": {"x": {"type": "string"}}},
            "B": {"properties": {"y": {"type": "string"}}},
        }
        assert _find_circular_definitions(defs) == set()

    def test_simple_circular(self):
        """A -> A should be detected as circular."""
        defs = {
            "A": {"properties": {"self": {"$ref": "#/$defs/A"}}},
        }
        assert "A" in _find_circular_definitions(defs)

    def test_mutual_circular(self):
        """A -> B -> A should detect both as circular."""
        defs = {
            "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"properties": {"a": {"$ref": "#/$defs/A"}}},
        }
        circular = _find_circular_definitions(defs)
        assert "A" in circular
        assert "B" in circular

    def test_chain_circular(self):
        """A -> B -> C -> A should detect all three."""
        defs = {
            "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"properties": {"c": {"$ref": "#/$defs/C"}}},
            "C": {"properties": {"a": {"$ref": "#/$defs/A"}}},
        }
        circular = _find_circular_definitions(defs)
        assert circular == {"A", "B", "C"}

    def test_partial_circular(self):
        """Only the circular part should be detected, not D."""
        defs = {
            "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"properties": {"a": {"$ref": "#/$defs/A"}}},
            "D": {"properties": {"x": {"type": "string"}}},
        }
        circular = _find_circular_definitions(defs)
        assert "A" in circular
        assert "B" in circular
        assert "D" not in circular

    def test_empty_definitions(self):
        """Empty definitions should return empty set."""
        assert _find_circular_definitions({}) == set()

    def test_ref_to_nonexistent(self):
        """$ref to a definition that doesn't exist should not crash."""
        defs = {
            "A": {"properties": {"b": {"$ref": "#/$defs/NonExistent"}}},
        }
        assert _find_circular_definitions(defs) == set()

    def test_ref_with_hash_prefix(self):
        """$ref with #/ prefix should be resolved correctly."""
        defs = {
            "A": {"properties": {"self": {"$ref": "#/$defs/A"}}},
        }
        assert "A" in _find_circular_definitions(defs)

    def test_ref_with_definitions_prefix(self):
        """$ref with definitions/ prefix should be resolved."""
        defs = {
            "A": {"properties": {"self": {"$ref": "#/definitions/A"}}},
        }
        assert "A" in _find_circular_definitions(defs)


class TestStripRefs:
    """Adversarial tests for _strip_refs."""

    def test_strip_basic_ref(self):
        """Basic $ref should be removed."""
        obj = {"$ref": "#/$defs/A", "type": "object"}
        _strip_refs(obj, 0, 15)
        assert "$ref" not in obj
        assert obj["type"] == "object"

    def test_strip_dynamic_ref(self):
        """$dynamicRef should also be removed."""
        obj = {"$dynamicRef": "#foo"}
        _strip_refs(obj, 0, 15)
        assert "$dynamicRef" not in obj

    def test_max_depth_prevents_recursion(self):
        """Should not recurse beyond max_depth."""
        obj = {"a": {"b": {"c": {"$ref": "#/$defs/Deep"}}}}
        _strip_refs(obj, 0, 1)
        # Inner $ref should NOT be stripped (depth limit reached)
        assert "$ref" in obj["a"]["b"]["c"]

    def test_max_depth_zero_strips_root(self):
        """Depth 0 should still strip $ref at root level."""
        obj = {"$ref": "#/$defs/A", "nested": {"$ref": "#/$defs/B"}}
        _strip_refs(obj, 0, 0)
        # Root $ref stripped, nested not touched
        assert "$ref" not in obj
        assert "$ref" in obj["nested"]

    def test_strip_metadata(self):
        """Metadata fields should be removed when strip_metadata=True."""
        obj = {
            "type": "object",
            "description": "test",
            "title": "Test",
            "examples": ["ex"],
            "default": "val",
            "format": "email",
            "$comment": "c",
            "readOnly": True,
            "writeOnly": False,
            "properties": {"a": {"type": "string"}},
        }
        _strip_refs(obj, 0, 15, strip_metadata=True)
        for field in ("description", "title", "examples", "default", "format",
                       "$comment", "readOnly", "writeOnly"):
            assert field not in obj, f"{field} should have been stripped"
        assert obj["type"] == "object"  # structural fields remain

    def test_aggressive_flatten_bare_object(self):
        """Bare {type: object} without properties should become type: string."""
        obj = {"type": "object"}
        _strip_refs(obj, 0, 15, aggressive=True)
        assert obj["type"] == "string"

    def test_aggressive_preserve_object_with_properties(self):
        """Object with properties should NOT be flattened."""
        obj = {"type": "object", "properties": {"a": {"type": "string"}}}
        _strip_refs(obj, 0, 15, aggressive=True)
        assert obj["type"] == "object"

    def test_aggressive_preserve_object_with_required(self):
        """Object with required should NOT be flattened."""
        obj = {"type": "object", "required": ["a"]}
        _strip_refs(obj, 0, 15, aggressive=True)
        assert obj["type"] == "object"

    def test_aggressive_removes_constraints(self):
        """Aggressive mode should remove constraint fields."""
        obj = {
            "type": "string",
            "enum": ["a", "b"],
            "const": "c",
            "minLength": 1,
            "maxLength": 100,
            "pattern": "^[a-z]+$",
        }
        _strip_refs(obj, 0, 15, aggressive=True)
        for field in ("enum", "const", "minLength", "maxLength", "pattern"):
            assert field not in obj, f"{field} should have been stripped"

    def test_list_processing(self):
        """List items should be processed recursively."""
        obj = [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]
        _strip_refs(obj, 0, 15)
        assert "$ref" not in obj[0]
        assert "$ref" not in obj[1]

    def test_additional_properties_true_removed(self):
        """additionalProperties: true should be removed with strip_metadata."""
        obj = {"type": "object", "additionalProperties": True}
        _strip_refs(obj, 0, 15, strip_metadata=True)
        assert "additionalProperties" not in obj

    def test_additional_properties_false_preserved(self):
        """additionalProperties: false should be preserved."""
        obj = {"type": "object", "additionalProperties": False}
        _strip_refs(obj, 0, 15, strip_metadata=True)
        assert obj["additionalProperties"] is False

    def test_additional_properties_dict_preserved(self):
        """additionalProperties: dict should be preserved."""
        obj = {"type": "object", "additionalProperties": {"type": "string"}}
        _strip_refs(obj, 0, 15, strip_metadata=True)
        assert isinstance(obj["additionalProperties"], dict)

    def test_empty_dict_input(self):
        """Empty dict should not crash."""
        obj = {}
        _strip_refs(obj, 0, 15)
        assert obj == {}

    def test_empty_list_input(self):
        """Empty list should not crash."""
        obj = []
        _strip_refs(obj, 0, 15)
        assert obj == []


class TestFlattenToolSchemas:
    """Adversarial tests for _flatten_tool_schemas."""

    def test_no_tools(self):
        """Body without tools should be returned unchanged."""
        body = {"model": "test", "messages": []}
        result = _flatten_tool_schemas(body)
        assert result is body  # same object modified in-place

    def test_empty_tools_list(self):
        """Empty tools list should not crash."""
        body = {"tools": []}
        result = _flatten_tool_schemas(body)
        assert result["tools"] == []

    def test_tool_without_function(self):
        """Tool without function key should be handled."""
        body = {"tools": [{"name": "raw_tool"}]}
        result = _flatten_tool_schemas(body)
        assert len(result["tools"]) == 1

    def test_tool_without_params(self):
        """Tool without parameters should be skipped."""
        body = {
            "tools": [{"function": {"name": "test", "parameters": None}}]
        }
        result = _flatten_tool_schemas(body)
        assert result["tools"][0]["function"]["parameters"] is None

    def test_tool_without_params_dict(self):
        """Tool with non-dict parameters should be skipped."""
        body = {
            "tools": [{"function": {"name": "test", "parameters": "string"}}]
        }
        result = _flatten_tool_schemas(body)
        assert result["tools"][0]["function"]["parameters"] == "string"

    def test_flatten_simple_ref(self):
        """Simple $ref should be stripped."""
        body = {
            "tools": [
                {
                    "function": {
                        "name": "test",
                        "parameters": {
                            "type": "object",
                            "$defs": {"Foo": {"type": "string"}},
                            "properties": {"val": {"$ref": "#/$defs/Foo"}},
                        },
                    }
                }
            ]
        }
        result = _flatten_tool_schemas(body)
        params = result["tools"][0]["function"]["parameters"]
        assert "$defs" not in params
        assert "$ref" not in params["properties"]["val"]

    def test_circular_ref_handling(self):
        """Circular $refs should be handled without infinite loop."""
        body = {
            "tools": [
                {
                    "function": {
                        "name": "test",
                        "parameters": {
                            "type": "object",
                            "$defs": {
                                "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
                                "B": {"properties": {"a": {"$ref": "#/$defs/A"}}},
                            },
                            "properties": {"node": {"$ref": "#/$defs/A"}},
                        },
                    }
                }
            ]
        }
        # Should not hang or crash
        result = _flatten_tool_schemas(body)
        params = result["tools"][0]["function"]["parameters"]
        assert "$defs" not in params

    def test_no_defs_no_refs(self):
        """Body without $defs or $refs should be returned unchanged."""
        body = {
            "tools": [
                {
                    "function": {
                        "name": "test",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                        },
                    }
                }
            ]
        }
        original_params = json.dumps(body["tools"][0]["function"]["parameters"])
        result = _flatten_tool_schemas(body)
        current_params = json.dumps(result["tools"][0]["function"]["parameters"])
        assert original_params == current_params

    def test_multiple_tools_mixed(self):
        """Multiple tools: some with $refs, some without."""
        body = {
            "tools": [
                {
                    "function": {
                        "name": "with_ref",
                        "parameters": {
                            "type": "object",
                            "$defs": {"T": {"type": "number"}},
                            "properties": {"val": {"$ref": "#/$defs/T"}},
                        },
                    }
                },
                {
                    "function": {
                        "name": "without_ref",
                        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                    }
                },
            ]
        }
        result = _flatten_tool_schemas(body)
        # First tool: $refs stripped
        assert "$defs" not in result["tools"][0]["function"]["parameters"]
        # Second tool: unchanged
        assert "$defs" not in result["tools"][1]["function"]["parameters"]


class TestConvertToolCalls:
    """Adversarial tests for convert_tool_calls."""

    def test_no_xml_passthrough(self):
        """Response without XML tool calls should be passed through."""
        resp = {
            "choices": [{"message": {"content": "Hello!"}, "finish_reason": "stop"}]
        }
        result = convert_tool_calls(resp)
        assert result is resp
        assert result["choices"][0]["message"]["content"] == "Hello!"

    def test_extract_from_content(self):
        """XML in content should be converted to tool_calls."""
        content = "\u2425<function=get_weather><parameter=city>NYC</parameter></function>\u2424"
        resp = {
            "choices": [
                {
                    "message": {"content": content},
                    "finish_reason": "stop",
                }
            ]
        }
        result = convert_tool_calls(resp)
        tool_calls = result["choices"][0]["message"]["tool_calls"]
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["city"] == "NYC"

    def test_extract_from_error(self):
        """XML in error.message should be converted (autoparser crash case)."""
        resp = {
            "error": {
                "message": "\u2425<function=test><parameter=x>1</parameter></function>\u2424"
            },
            "model": "test-model",
        }
        result = convert_tool_calls(resp)
        assert "choices" in result
        assert result["choices"][0]["message"]["tool_calls"]
        assert result["choices"][0]["finish_reason"] == "tool_calls"

    def test_multiple_tool_calls(self):
        """Multiple XML tool calls should all be extracted."""
        content = (
            "\u2425<function=f1><parameter=a>1</parameter></function>\u2424"
            "\u2425<function=f2><parameter=b>2</parameter></function>\u2424"
        )
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        tool_calls = result["choices"][0]["message"]["tool_calls"]
        assert len(tool_calls) == 2
        assert tool_calls[0]["id"] == "call_0"
        assert tool_calls[1]["id"] == "call_1"

    def test_json_param_parsing(self):
        """JSON values in parameters should be parsed."""
        content = '\u2425<function=f><parameter=x>{"nested": true}</parameter></function>\u2424'
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        args = json.loads(
            result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert args["x"] == {"nested": True}

    def test_invalid_json_param_fallback(self):
        """Invalid JSON in parameters should fall back to string."""
        content = "\u2425<function=f><parameter=x>plain text value</parameter></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        args = json.loads(
            result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert args["x"] == "plain text value"

    def test_empty_content(self):
        """Empty content should not crash."""
        resp = {"choices": [{"message": {"content": ""}}]}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_none_content(self):
        """None content should not crash."""
        resp = {"choices": [{"message": {"content": None}}]}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_malformed_xml_no_close(self):
        """Malformed XML without closing tag should not crash, passthrough."""
        content = "\u2425<function=test><parameter=x>1</parameter>"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_content_cleaned_after_extraction(self):
        """XML tags should be removed from content after extraction."""
        content = "Hello! \u2425<function=f></function>\u2424 World"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        cleaned = result["choices"][0]["message"]["content"]
        assert "\u2425" not in cleaned
        assert "\u2424" not in cleaned
        assert "Hello" in cleaned


class TestConvertToolCallsEdgeCases:
    """Edge cases that might break convert_tool_calls."""

    def test_empty_choices(self):
        """Empty choices list should not crash."""
        resp = {"choices": []}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_missing_message_key(self):
        """Choice without message key should not crash."""
        resp = {"choices": [{"finish_reason": "stop"}]}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_unicode_in_params(self):
        """Unicode characters in parameters should be handled."""
        content = "\u2425<function=f><parameter=x>你好世界</parameter></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        assert len(result["choices"][0]["message"]["tool_calls"]) == 1

    def test_newlines_in_params(self):
        """Newlines in parameter values should be handled."""
        content = "\u2425<function=f><parameter=x>line1\nline2</parameter></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        args = json.loads(
            result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert "\n" in args["x"]

    def test_function_name_with_hyphens(self):
        """Function names with hyphens should be matched."""
        content = "\u2425<function=my-tool-v2></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        name = result["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        assert name == "my-tool-v2"

    def test_function_name_with_underscores(self):
        """Function names with underscores should be matched."""
        content = "\u2425<function=my_tool_v2></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        name = result["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        assert name == "my_tool_v2"

    def test_empty_function_name(self):
        """Empty function name should not match the regex."""
        content = "\u2425<function></function>\u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        # The regex requires [\w-]+ so empty name won't match
        assert result is resp

    def test_no_choices_key(self):
        """Response without choices key should not crash."""
        resp = {"model": "test"}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_error_without_message(self):
        """Error without message key should not crash."""
        resp = {"error": {"code": 500}}
        result = convert_tool_calls(resp)
        assert result is resp

    def test_whitespace_after_opening_tag_not_supported(self):
        r"""Known limitation: extra whitespace between <tool_call> and <function> is NOT supported.
        The regex r'█\s*<function=...>' has \s* but the █ character must be present.
        A trailing space after the closing XML marker breaks the match.
        This documents current behavior, not a bug."""
        content = "\u2425 <function=f><parameter=x>1</parameter></function> \u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        # Whitespace variations cause passthrough
        assert result is resp

    def test_whitespace_around_equals_not_supported(self):
        """Known limitation: whitespace around = in <function= name> is NOT supported.
        The regex requires <function=name> without spaces around =.
        This documents the current behavior, not a bug."""
        content = "\u2425  <function= f > <parameter=x> 1 </parameter> </function>  \u2424"
        resp = {"choices": [{"message": {"content": content}}]}
        result = convert_tool_calls(resp)
        # The regex does not support whitespace around =, so this passes through
        assert result is resp


class TestComputeSha256:
    """Adversarial tests for compute_sha256."""

    def test_known_hash(self, tmp_path):
        """Known content should produce known hash."""
        filepath = tmp_path / "test.bin"
        filepath.write_bytes(b"hello world")
        result = compute_sha256(str(filepath))
        expected = hashlib.sha256(b"hello world").hexdigest()
        assert result == expected

    def test_empty_file(self, tmp_path):
        """Empty file should produce SHA256 of empty string."""
        filepath = tmp_path / "empty.bin"
        filepath.write_bytes(b"")
        result = compute_sha256(str(filepath))
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected

    def test_large_file(self, tmp_path):
        """Large file should be hashed correctly via streaming."""
        filepath = tmp_path / "large.bin"
        data = os.urandom(10 * 1024 * 1024)  # 10MB
        filepath.write_bytes(data)
        result = compute_sha256(str(filepath))
        expected = hashlib.sha256(data).hexdigest()
        assert result == expected

    def test_file_not_found(self):
        """Non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            compute_sha256("/nonexistent/path/file.gguf")

    def test_unicode_content(self, tmp_path):
        """Files with unicode content should hash correctly."""
        filepath = tmp_path / "unicode.txt"
        filepath.write_text("你好世界 🌍", encoding="utf-8")
        result = compute_sha256(str(filepath))
        expected = hashlib.sha256("你好世界 🌍".encode("utf-8")).hexdigest()
        assert result == expected

    def test_binary_gguf_like_content(self, tmp_path):
        """Binary content like GGUF files should hash correctly."""
        filepath = tmp_path / "fake.gguf"
        # GGUF magic bytes + random data
        data = b"GGUF" + os.urandom(1024 * 1024)
        filepath.write_bytes(data)
        result = compute_sha256(str(filepath))
        expected = hashlib.sha256(data).hexdigest()
        assert result == expected


class TestVerifyModelIntegrity:
    """Adversarial tests for verify_model_integrity."""

    def test_model_with_matching_hashes(self):
        """Model with correct SHA256 in config should pass."""
        model_name = list(MODELS.keys())[0]
        result = verify_model_integrity(model_name)
        assert result["ok"] is True
        assert result["passed"] > 0
        assert result["total"] > 0

    def test_nonexistent_model(self):
        """Non-existent model name should return ok=False."""
        result = verify_model_integrity("this-model-does-not-exist")
        assert result["ok"] is False
        assert result["checks"] == {}

    def test_checksums_are_hex_strings(self):
        """All SHA256 values should be 64-char hex strings."""
        model_name = list(MODELS.keys())[0]
        result = verify_model_integrity(model_name)
        for label, check in result["checks"].items():
            if not check.get("skipped"):
                assert len(check["expected"]) == 64
                assert len(check["actual"]) == 64

    def test_tampered_file_detected(self, tmp_path, monkeypatch):
        """Tampered file should be detected as mismatch."""
        # Create a fake model config with a known file
        import yaml
        fake_config = {
            "models": {
                "fake-model": {
                    "path": str(tmp_path / "fake.gguf"),
                    "sha256": "0" * 64,  # wrong hash
                }
            }
        }
        # Write a file with known content
        filepath = tmp_path / "fake.gguf"
        filepath.write_bytes(b"not the expected content")

        # Monkeypatch MODELS
        monkeypatch.setattr("scheduler.MODELS", fake_config["models"])
        from scheduler import verify_model_integrity as vmi
        result = vmi("fake-model")
        assert result["ok"] is False
        assert result["checks"]["main"]["match"] is False

    def test_missing_file_detected(self, monkeypatch):
        """Missing file should be detected."""
        import yaml
        fake_config = {
            "models": {
                "fake-model": {
                    "path": "/definitely/does/not/exist.gguf",
                    "sha256": "abc123",
                }
            }
        }
        monkeypatch.setattr("scheduler.MODELS", fake_config["models"])
        from scheduler import verify_model_integrity as vmi
        result = vmi("fake-model")
        assert result["ok"] is False
        assert result["checks"]["main"]["match"] is False
        assert result["checks"]["main"]["actual"] is None

    def test_skipped_checks_dont_affect_ok(self, monkeypatch):
        """Models without sha256 configured should not fail."""
        fake_config = {
            "models": {
                "no-sha-model": {
                    "path": "/some/path.gguf",
                    # no sha256 field
                }
            }
        }
        monkeypatch.setattr("scheduler.MODELS", fake_config["models"])
        from scheduler import verify_model_integrity as vmi
        result = vmi("no-sha-model")
        # Should pass because checks are skipped
        assert result["ok"] is True
        assert result["checks"]["main"]["skipped"] is True
