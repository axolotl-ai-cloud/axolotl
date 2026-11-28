"""
tests for jinja_template_analyzer
"""

from pathlib import Path

import pytest

from axolotl.prompt_strategies.jinja_template_analyzer import JinjaTemplateAnalyzer
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__, log_level="DEBUG")


class TestJinjaTemplateAnalyzer:
    """
    tests for jinja_template_analyzer
    """

    def test_basic_variable_extraction(self, basic_jinja_template_analyzer):
        """Test that all top-level variables are correctly extracted."""
        LOG.info("Testing with train_on_inputs=True")

        variables = basic_jinja_template_analyzer.get_template_variables()
        expected_vars = {"messages", "add_generation_prompt", "eos_token", "message"}
        assert set(variables.keys()) == expected_vars

    def test_mixtral_variable_extraction(self, mistral_jinja_template_analyzer):
        """Test that all top-level variables are correctly extracted."""
        LOG.info("Testing with train_on_inputs=True")

        variables = mistral_jinja_template_analyzer.get_template_variables()
        expected_vars = {
            "messages",
            "content",
            "eos_token",
            "message",
            "tools",
            "system_message",
            "loop_messages",
            "ns",
            "tool_call",
            "tool",
            "loop",
            "bos_token",
            "raise_exception",
        }
        assert set(variables.keys()) == expected_vars
        message_vars = variables["message"]
        assert message_vars == {"role", "content", "tool_calls", "tool_call_id"}

    def test_message_property_access(self, basic_jinja_template_analyzer):
        """Test that properties accessed on 'message' variable are correctly identified."""
        LOG.info("Testing message property access")

        variables = basic_jinja_template_analyzer.get_template_variables()
        assert "messages" in variables
        assert "message" in variables
        assert "role" in variables["message"]
        assert "content" in variables["message"]

    def test_detailed_analysis(self, basic_jinja_template_analyzer):
        """Test the detailed analysis of variable usage."""
        LOG.info("Testing detailed analysis")

        analysis = basic_jinja_template_analyzer.analyze_template()

        assert analysis["messages"]["is_iterated"] is True
        assert "role" in analysis["message"]["accessed_properties"]
        assert "content" in analysis["message"]["accessed_properties"]

        assert analysis["add_generation_prompt"]["is_conditional"] is True
        assert len(analysis["add_generation_prompt"]["accessed_properties"]) == 0

        assert not analysis["eos_token"]["is_iterated"]
        assert len(analysis["eos_token"]["accessed_properties"]) == 0

    def test_nested_property_access(self):
        """Test handling of nested property access."""
        LOG.info("Testing nested property access")

        template = """{{ user.profile.name }}{{ user.settings['preference'] }}"""
        analyzer = JinjaTemplateAnalyzer(template)
        variables = analyzer.get_template_variables()

        assert "user" in variables
        assert "profile" in variables["user"]
        assert "settings" in variables["user"]

    def test_loop_variable_handling(self):
        """Test handling of loop variables and their properties."""
        LOG.info("Testing loop variable handling")

        template = """
        {% for item in items %}
            {{ item.name }}
            {% for subitem in item.subitems %}
                {{ subitem.value }}
            {% endfor %}
        {% endfor %}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        analysis = analyzer.analyze_template()

        assert analysis["items"]["is_iterated"]
        assert "name" in analysis["item"]["accessed_properties"]
        assert "subitems" in analysis["item"]["accessed_properties"]

    def test_conditional_variable_usage(self):
        """Test detection of variables used in conditional statements."""
        LOG.info("Testing conditional variable usage")

        template = """
        {% if user.is_admin and config.debug_mode %}
            {{ debug_info }}
        {% endif %}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        analysis = analyzer.analyze_template()

        assert analysis["user"]["is_conditional"]
        assert analysis["config"]["is_conditional"]
        assert "is_admin" in analysis["user"]["accessed_properties"]
        assert "debug_mode" in analysis["config"]["accessed_properties"]

    def test_complex_expressions(self):
        """Test handling of complex expressions and filters."""
        LOG.info("Testing complex expressions and filters")

        template = """
        {{ user.name | upper }}
        {{ messages | length > 0 and messages[0].content }}
        {{ data['key'].nested['value'] }}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        variables = analyzer.get_template_variables()

        assert "user" in variables
        assert "name" in variables["user"]
        assert "messages" in variables
        assert "content" in variables["messages"]
        assert "data" in variables

    def test_basic_msg_vars(self, basic_jinja_template_analyzer):
        """Test that the basic message variables are correctly identified."""
        LOG.info("Testing basic message variables")

        variables = basic_jinja_template_analyzer.get_message_vars()
        assert variables == {"role", "content"}

    def test_mixtral_msg_vars(self, mistral_jinja_template_analyzer):
        """Test that the mixtral message variables are correctly identified."""
        LOG.info("Testing mixtral message variables")

        variables = mistral_jinja_template_analyzer.get_message_vars()
        assert variables == {"role", "content", "tool_calls", "tool_call_id"}

    def test_dict_get_method_access(self):
        """Test that message.get('key') extracts 'key' instead of 'get'."""
        template = """
        {% for message in messages %}
            {% set r = message.get('reasoning') or message.get('reasoning_content', '') %}
            {{ message.get(dynamic_key) }}
            {{ messages[0].get('system_note') }}
            {{ message['content'] }}
        {% endfor %}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        msg_vars = analyzer.get_message_vars()

        assert "reasoning" in msg_vars
        assert "reasoning_content" in msg_vars
        assert "system_note" in msg_vars
        assert "content" in msg_vars
        assert "get" not in msg_vars

    def test_indexed_alias_and_multihop_vars(self):
        """Test indexed aliases (EXAONE 4) and multi-hop slice aliases (Gemma 4)."""
        template = """
        {% set loop_messages = messages[1:] %}
        {% for i in range(messages | length) %}
            {% set msg = messages[i] %}
            {{ msg.role }} {{ msg.tool_calls }} {{ msg.reasoning_content }}
        {% endfor %}
        {% for k in range(loop_messages | length) %}
            {% set follow = loop_messages[k] %}
            {{ follow.get('name') }} {{ follow.get('tool_call_id') }}
        {% endfor %}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        msg_vars = analyzer.get_message_vars()

        assert {
            "role",
            "tool_calls",
            "reasoning_content",
            "name",
            "tool_call_id",
        }.issubset(msg_vars)
        assert "get" not in msg_vars

    def test_custom_loop_var_and_no_nested_leakage(self):
        """Test custom loop target names without leaking nested field sub-keys."""
        template = """
        {% for turn in messages %}
            {% set body = turn.content %}
            {{ body }}
            {% for tc in turn['tool_calls'] %}
                {{ tc.function.name }}
            {% endfor %}
        {% endfor %}
        """
        analyzer = JinjaTemplateAnalyzer(template)
        msg_vars = analyzer.get_message_vars()

        assert "content" in msg_vars
        assert "tool_calls" in msg_vars
        assert "function" not in msg_vars
        assert "name" not in msg_vars

    def test_loop_target_without_property_access_and_reused_target_name(self):
        """Test loop targets with no property access and reused target names across loops."""
        # Loop variable with no property access should not raise KeyError on accessed_indices
        plain_loop = "{% for turn in messages %}{{ turn }}{% endfor %}"
        assert JinjaTemplateAnalyzer(plain_loop).get_message_vars() == set()

        # Reusing the same loop variable name across separate loops should not drop messages' alias
        reused_target = """
        {% for turn in messages %}{{ turn.reasoning_content }}{% endfor %}
        {% for turn in tools %}{{ turn.description }}{% endfor %}
        """
        msg_vars = JinjaTemplateAnalyzer(reused_target).get_message_vars()
        assert "reasoning_content" in msg_vars

        # Reusing the same {% set %} alias name across separate loops should not drop messages' alias
        reused_set = """
        {% for i in range(messages | length) %}{% set item = messages[i] %}{{ item.tool_calls }}{% endfor %}
        {% for j in range(tools | length) %}{% set item = tools[j] %}{{ item.description }}{% endfor %}
        """
        set_vars = JinjaTemplateAnalyzer(reused_set).get_message_vars()
        assert "tool_calls" in set_vars

    def test_gemma4_and_exaone4_templates(self):
        """Regression test on the real bundled Gemma 4 and EXAONE 4 templates."""
        templates_dir = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "axolotl"
            / "utils"
            / "chat_templates"
            / "templates"
        )

        gemma4_vars = JinjaTemplateAnalyzer(
            (templates_dir / "gemma4.jinja").read_text(encoding="utf-8")
        ).get_message_vars()
        assert {
            "role",
            "content",
            "reasoning",
            "reasoning_content",
            "tool_calls",
            "tool_responses",
            "name",
            "tool_call_id",
        }.issubset(gemma4_vars)
        assert "get" not in gemma4_vars

        exaone4_vars = JinjaTemplateAnalyzer(
            (templates_dir / "exaone4.jinja").read_text(encoding="utf-8")
        ).get_message_vars()
        assert {
            "role",
            "content",
            "reasoning_content",
            "tool_calls",
        }.issubset(exaone4_vars)


if __name__ == "__main__":
    pytest.main([__file__])
