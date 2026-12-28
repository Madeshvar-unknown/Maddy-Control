package com.maddy.control

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AlarmTimeParserTest {

    @Test
    fun parsesDotAndColonAndHalfPastTimeFormats() {
        val t1 = NeedleRouter.parseClockTime("Wake me up at 7.30am tomorrow")
        assertNotNull(t1)
        assertEquals(7, t1!!.hour)
        assertEquals(30, t1.minute)

        val t2 = NeedleRouter.parseClockTime("wake me tomorrow at 10:00 a.m.")
        assertNotNull(t2)
        assertEquals(10, t2!!.hour)
        assertEquals(0, t2.minute)

        val t3 = NeedleRouter.parseClockTime("alarm at 6.45 p.m.")
        assertNotNull(t3)
        assertEquals(18, t3!!.hour)
        assertEquals(45, t3.minute)

        val t4 = NeedleRouter.parseClockTime("set alarm for 06:30")
        assertNotNull(t4)
        assertEquals(6, t4!!.hour)
        assertEquals(30, t4.minute)

        val t5 = NeedleRouter.parseClockTime("set alarm for 7 am")
        assertNotNull(t5)
        assertEquals(7, t5!!.hour)
        assertEquals(0, t5.minute)

        val t6 = NeedleRouter.parseClockTime("set alarm for 7pm")
        assertNotNull(t6)
        assertEquals(19, t6!!.hour)
        assertEquals(0, t6.minute)

        val t7 = NeedleRouter.parseClockTime("alarm at half past 7")
        assertNotNull(t7)
        assertEquals(7, t7!!.hour)
        assertEquals(30, t7.minute)

        val t8 = NeedleRouter.parseClockTime("alarm at half past 7 pm")
        assertNotNull(t8)
        assertEquals(19, t8!!.hour)
        assertEquals(30, t8.minute)
    }

    @Test
    fun parsesHourOnlyAndSpacedDottedAmPmFormats() {
        val cases = listOf(
            "set alarm at 8 a.m. tomorrow" to (8 to 0),
            "8 a.m." to (8 to 0),
            "8 p.m." to (20 to 0),
            "10 a.m." to (10 to 0),
            "7.30 a.m." to (7 to 30),
            "8 a. m." to (8 to 0),
            "8 p. m." to (20 to 0),
            "8 a m" to (8 to 0),
            "8 p m" to (20 to 0),
            "7.30 a. m." to (7 to 30),
            "12 a.m." to (0 to 0),
            "12 p.m." to (12 to 0),
        )
        for ((input, expected) in cases) {
            val parsed = NeedleRouter.parseClockTime(input)
            assertNotNull("Expected time for \"$input\"", parsed)
            assertEquals("Hour mismatch for \"$input\"", expected.first, parsed!!.hour)
            assertEquals("Minute mismatch for \"$input\"", expected.second, parsed.minute)
            assertTrue("Expected hasTimeExpression for \"$input\"", NeedleRouter.hasTimeExpression(input))
        }

        val routed = NeedleRouter.matchFastPreRoute("set alarm at 8 a.m. tomorrow")
        assertNotNull(routed)
        assertEquals("set_alarm", routed!!.toolCalls.first().name)
        assertEquals(8, routed.toolCalls.first().arguments.getInt("hour"))
        assertEquals(0, routed.toolCalls.first().arguments.getInt("minute"))
    }

    @Test
    fun separatesCasualChatFromToolPromptsAndSanitizesMalformedToolCalls() {
        val casualInputs = listOf(
            "hi maddy what you are doing",
            "what's your specialisation",
            "I'm exhausted",
        )
        for (input in casualInputs) {
            assertTrue(
                "Casual input should not inject tools: \"$input\"",
                MaddyAgentManager.selectToolsForPrompt(input).isEmpty(),
            )
            assertEquals(
                MaddyAgentManager.CASUAL_SYSTEM_PROMPT,
                MaddyAgentManager.buildSystemPromptForPrompt(input),
            )
        }

        val alarmTools = MaddyAgentManager.selectToolsForPrompt("set alarm at 8 a.m. tomorrow")
        assertEquals(listOf("set_alarm"), alarmTools.map { it.name })
        val alarmPrompt = MaddyAgentManager.buildSystemPromptForPrompt("set alarm at 8 a.m. tomorrow")
        assertTrue(alarmPrompt.contains("<|tool_list_start|>["))
        assertTrue(alarmPrompt.contains("]<|tool_list_end|>"))
        assertFalse(alarmPrompt.contains("<tool_call>"))
        assertFalse(alarmPrompt.contains("Downloads"))

        val dupeTools = MaddyAgentManager.selectToolsForPrompt("find duplicate files in my photos")
        assertTrue(dupeTools.any { it.name == "find_duplicates" })
        val dupePrompt = MaddyAgentManager.buildSystemPromptForPrompt("find duplicate files in my photos")
        assertFalse(dupePrompt.contains("Downloads"))

        // Malformed <tool_call fragment must never leak to chat or TTS.
        val malformed = "<tool_call{\"name\":\"find_duplicates\",\"args\":{\"folder\":\"Downloads\"}}]"
        assertTrue(MaddyAgentManager.containsToolCallMarker(malformed))
        assertEquals("", MaddyAgentManager.sanitizeOutput(malformed))
        assertEquals("Sure!", MaddyAgentManager.sanitizeOutput("Sure! <tool_call{\"name\":\"x\"}}]"))

        // Valid LFM2.5 tool call with parentheses inside quoted string.
        val validPythonic =
            "<|tool_call_start|>[set_alarm(hour=8, minute=0, label=\"Wake up (early)\")]<|tool_call_end|>"
        assertTrue(MaddyAgentManager.containsToolCallMarker(validPythonic))
        assertEquals("", MaddyAgentManager.sanitizeOutput(validPythonic))
        val parsed = MaddyAgentManager.parseToolCallJson(validPythonic, setOf("set_alarm"))
        assertNotNull(parsed)
        assertEquals("set_alarm", parsed!!.first)
        assertEquals(8, parsed.second.getInt("hour"))
        assertEquals(0, parsed.second.getInt("minute"))
        assertEquals("Wake up (early)", parsed.second.getString("label"))

        // Truncated Pythonic tool call must be rejected.
        val truncated = "<|tool_call_start|>[set_alarm(hour="
        assertTrue(MaddyAgentManager.containsToolCallMarker(truncated))
        assertNull(MaddyAgentManager.parseToolCallJson(truncated, setOf("set_alarm")))
        assertEquals("", MaddyAgentManager.sanitizeOutput(truncated))

        // Streaming partial prefix guard prevents flashing <tool_call or <|tool_call_start|>.
        assertTrue(MaddyAgentManager.hasPendingControlPrefix("<tool"))
        assertTrue(MaddyAgentManager.hasPendingControlPrefix("<|tool_call_st"))
        assertFalse(MaddyAgentManager.hasPendingControlPrefix("I am doing great!"))
    }

    @Test
    fun detectsMissingTimeAndBlocksHallucinatedLabels() {
        assertNull(NeedleRouter.parseClockTime("set an alarm for tomorrow"))
        assertFalse(NeedleRouter.hasTimeExpression("set an alarm for tomorrow"))

        assertNull(NeedleRouter.parseClockTime("set an alarm for Tommorow"))
        assertFalse(NeedleRouter.hasTimeExpression("set an alarm for Tommorow"))

        assertTrue(NeedleRouter.hasTimeExpression("Wake me up at 7.30am tomorrow"))
        assertTrue(NeedleRouter.hasTimeExpression("remind me in 30 minutes to stretch"))

        assertEquals("", NeedleRouter.sanitizeAlarmLabel("Buy groceries", "set an alarm for tomorrow"))
        assertEquals("Gym", NeedleRouter.sanitizeAlarmLabel("Gym", "alarm at 6.45 p.m. for gym"))
        assertEquals("Standup meeting", NeedleRouter.sanitizeAlarmLabel("Standup meeting", "remind me at 10:00 a.m. for standup meeting"))
    }

    @Test
    fun stripsStyleTagsWithoutBlankingValidOutput() {
        assertEquals(
            "Hello there!",
            MaddyAgentManager.sanitizeOutput("[calm] Hello there! [excited]"),
        )
        assertEquals(
            "[calm]",
            MaddyAgentManager.sanitizeOutput("[calm]"),
        )
    }
}
