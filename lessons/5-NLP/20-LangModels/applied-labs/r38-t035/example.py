"""Applied Lab R38-T035: Prompt-Template Escaping & Refactored Baseline.

This module demonstrates safe prompt template variable interpolation for LLMs:
- Validates declared template variables against provided arguments.
- Strictly rejects missing or unknown variable keys.
- Ensures braces inside user data remain literal and are not evaluated as format codes.
- Implements a monolithic baseline and a refactored version with an extracted
  validation responsibility, demonstrating before/after behavioral equivalence.

SECURITY NOTE:
Templating guarantees syntactic boundary separation and literal brace preservation.
However, templating alone DOES NOT prevent semantic prompt injection (e.g., adversarial
user inputs that instruct the model to "ignore previous instructions").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Set


class PromptTemplateError(Exception):
    """Base exception for prompt template formatting errors."""


class MissingVariableError(PromptTemplateError):
    """Raised when a declared template variable is missing from the input."""

    def __init__(self, missing_key: str):
        super().__init__(f"Missing required template variable: '{missing_key}'")
        self.missing_key = missing_key


class UnexpectedVariableError(PromptTemplateError):
    """Raised when an unrecognized variable is supplied to the template."""

    def __init__(self, unexpected_key: str):
        super().__init__(f"Unexpected variable provided to template: '{unexpected_key}'")
        self.unexpected_key = unexpected_key


# Regex to detect declared template placeholders like {name}, {topic}
PLACEHOLDER_REGEX = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def extract_template_keys(template: str) -> set[str]:
    """Find all unique declared placeholder names within a template string."""
    return set(PLACEHOLDER_REGEX.findall(template))


# =====================================================================
# 1. Monolithic Baseline Implementation
# =====================================================================

def render_prompt_baseline(template: str, variables: Mapping[str, Any]) -> str:
    """Monolithic baseline: extracts keys, validates inputs, and substitutes literals."""
    expected_keys = extract_template_keys(template)
    provided_keys = set(variables.keys())

    # Check for missing keys
    missing = expected_keys - provided_keys
    if missing:
        raise MissingVariableError(sorted(missing)[0])

    # Check for unexpected keys
    extra = provided_keys - expected_keys
    if extra:
        raise UnexpectedVariableError(sorted(extra)[0])

    # Safe substitution: replace each placeholder with exact string value
    # User strings containing braces remain literal because we do not use str.format()
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(variables[key])

    return PLACEHOLDER_REGEX.sub(replacer, template)


# =====================================================================
# 2. Refactored Architecture (Extracted Validator Responsibility)
# =====================================================================

@dataclass(frozen=True)
class TemplateContractValidator:
    """Extracted responsibility: encapsulates validation of template parameters."""

    expected_keys: set[str]

    @classmethod
    def from_template(cls, template: str) -> TemplateContractValidator:
        return cls(expected_keys=extract_template_keys(template))

    def validate(self, variables: Mapping[str, Any]) -> None:
        """Validate that variables strictly match declared expected keys."""
        provided_keys = set(variables.keys())

        missing = self.expected_keys - provided_keys
        if missing:
            raise MissingVariableError(sorted(missing)[0])

        extra = provided_keys - self.expected_keys
        if extra:
            raise UnexpectedVariableError(sorted(extra)[0])


class SafePromptRenderer:
    """Renders prompt templates with strict validation and literal brace protection."""

    def __init__(self, template: str):
        self.template = template
        self.validator = TemplateContractValidator.from_template(template)

    def render(self, variables: Mapping[str, Any]) -> str:
        """Validate and safely substitute user data into template."""
        self.validator.validate(variables)

        # Substitute each placeholder safely without recursing or evaluating inner braces
        def replacer(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(variables[key])

        return PLACEHOLDER_REGEX.sub(replacer, self.template)


def render_prompt(template: str, variables: Mapping[str, Any]) -> str:
    """Public helper matching the standard contract using the refactored architecture."""
    renderer = SafePromptRenderer(template)
    return renderer.render(variables)


def verify_refactoring_equivalence(template: str, variables: Mapping[str, Any]) -> bool:
    """Verify that baseline and refactored produce identical output or exceptions."""
    try:
        res_baseline = render_prompt_baseline(template, variables)
        err_baseline = None
    except Exception as e:
        res_baseline = None
        err_baseline = type(e)

    try:
        res_refactored = render_prompt(template, variables)
        err_refactored = None
    except Exception as e:
        res_refactored = None
        err_refactored = type(e)

    if err_baseline or err_refactored:
        return err_baseline == err_refactored

    return res_baseline == res_refactored


def run_demo() -> int:
    """Run demonstration with the assignment fixtures."""
    template = "Hello {name}, welcome to {topic}."

    print("=== R38-T035: Prompt-Template Escaping & Equivalence Demo ===")
    print(f"Template: {template}")

    # 1. Normal valid render
    valid_vars = {"name": "Alice", "topic": "Deep Learning"}
    print("\n1. Valid Render:")
    print("   Output:", render_prompt(template, valid_vars))

    # 2. Literal braces inside user data
    literal_vars = {"name": "Bob {admin=true}", "topic": "NLP {special}"}
    print("\n2. Literal Braces in User Input:")
    print("   Output:", render_prompt(template, literal_vars))

    # 3. Missing variable rejection
    print("\n3. Missing Variable Check (missing 'topic'):")
    try:
        render_prompt(template, {"name": "Charlie"})
    except MissingVariableError as err:
        print("   Correctly caught:", err)

    # 4. Unknown variable rejection
    print("\n4. Unexpected Variable Check:")
    try:
        render_prompt(template, {"name": "Dave", "topic": "AI", "extra": "exploit"})
    except UnexpectedVariableError as err:
        print("   Correctly caught:", err)

    # 5. Baseline vs Refactored Equivalence
    equiv = verify_refactoring_equivalence(template, literal_vars)
    print("\n5. Baseline vs Refactored Equivalence on Literal Fixture:", equiv)

    return 0


if __name__ == "__main__":
    run_demo()
