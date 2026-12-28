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
