package com.maddy.control

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/** Local SQLite store for offline reminders (`reminders` table). */
class ReminderStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    data class Reminder(
        val id: Long,
        val title: String,
        val triggerAtMs: Long,
        val isDone: Boolean,
    )

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $TABLE (
                $COL_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                $COL_TITLE TEXT NOT NULL,
                $COL_TRIGGER_AT_MS INTEGER NOT NULL,
                $COL_IS_DONE INTEGER NOT NULL DEFAULT 0
            )
            """.trimIndent(),
        )
        db.execSQL(
            "CREATE INDEX IF NOT EXISTS idx_reminders_active ON $TABLE($COL_IS_DONE, $COL_TRIGGER_AT_MS)",
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        onCreate(db)
    }

    fun insert(title: String, triggerAtMs: Long): Long {
        val values = ContentValues().apply {
            put(COL_TITLE, title.trim())
            put(COL_TRIGGER_AT_MS, triggerAtMs)
            put(COL_IS_DONE, 0)
        }
        return writableDatabase.insertOrThrow(TABLE, null, values)
    }

    fun markDone(id: Long): Boolean {
        val values = ContentValues().apply { put(COL_IS_DONE, 1) }
        val updated = writableDatabase.update(
            TABLE,
            values,
            "$COL_ID = ?",
            arrayOf(id.toString()),
        )
        return updated > 0
    }

    fun getById(id: Long): Reminder? {
        readableDatabase.query(
            TABLE,
            arrayOf(COL_ID, COL_TITLE, COL_TRIGGER_AT_MS, COL_IS_DONE),
            "$COL_ID = ?",
            arrayOf(id.toString()),
            null,
            null,
            null,
            "1",
        ).use { cursor ->
            if (!cursor.moveToFirst()) return null
            return Reminder(
                id = cursor.getLong(0),
                title = cursor.getString(1),
                triggerAtMs = cursor.getLong(2),
                isDone = cursor.getInt(3) != 0,
            )
        }
    }

    fun listUpcoming(limit: Int = 20): List<Reminder> {
        val results = mutableListOf<Reminder>()
        readableDatabase.query(
            TABLE,
            arrayOf(COL_ID, COL_TITLE, COL_TRIGGER_AT_MS, COL_IS_DONE),
            "$COL_IS_DONE = 0",
            null,
            null,
            null,
            "$COL_TRIGGER_AT_MS ASC",
            limit.coerceIn(1, 100).toString(),
        ).use { cursor ->
            while (cursor.moveToNext()) {
                results += Reminder(
                    id = cursor.getLong(0),
                    title = cursor.getString(1),
                    triggerAtMs = cursor.getLong(2),
                    isDone = cursor.getInt(3) != 0,
                )
            }
        }
        return results
    }

    companion object {
        private const val DB_NAME = "maddy_reminders.db"
        private const val DB_VERSION = 1
        private const val TABLE = "reminders"
        private const val COL_ID = "id"
        private const val COL_TITLE = "title"
        private const val COL_TRIGGER_AT_MS = "trigger_at_ms"
        private const val COL_IS_DONE = "is_done"
    }
}
