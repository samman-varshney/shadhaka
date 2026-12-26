import os
from typing import Sequence

from dotenv import load_dotenv
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import (
    BaseMessage,
    message_to_dict,
    messages_from_dict,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from psycopg import Connection, connect, sql
from psycopg.types.json import Jsonb

"""
Steps to replicate this example:
1. Create a Supabase account at https://supabase.com and create a new project.
2. Set `DATABASE_URL` in your `.env` file using the PostgreSQL connection string
   from Project Settings -> Database.
3. In the Supabase SQL Editor, create the `chat_history` table:
    CREATE TABLE chat_history (
        id BIGSERIAL PRIMARY KEY,
        session_id TEXT NOT NULL,
        message JSONB NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW()
    );
    CREATE INDEX idx_chat_history_session_id ON chat_history (session_id);
4. Ensure your database connection allows access from your network.
"""

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL must be set in your environment or .env file.")

SESSION_ID = "session_123"  # This could be a username or a unique ID
TABLE_NAME = "chat_history"


class SupabaseChatMessageHistory(BaseChatMessageHistory):
    """Chat message history stored in a Supabase PostgreSQL table."""

    def __init__(
        self, session_id: str, table_name: str, connection: Connection
    ) -> None:
        self.session_id = session_id
        self.table_name = table_name
        self.connection = connection
        self.messages: list[BaseMessage] = self._load_messages()

    def _load_messages(self) -> list[BaseMessage]:
        """Retrieve messages for the current session ordered by insertion."""
        query = sql.SQL(
            "SELECT message FROM {} WHERE session_id = %s ORDER BY id"
        ).format(sql.Identifier(self.table_name))
        with self.connection.transaction():
            rows = self.connection.execute(query, (self.session_id,)).fetchall()
        return messages_from_dict([row[0] for row in rows])

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Persist a sequence of messages to the Supabase table."""
        rows = [
            (self.session_id, Jsonb(message_to_dict(msg)))
            for msg in messages
        ]
        if rows:
            query = sql.SQL(
                "INSERT INTO {} (session_id, message) VALUES (%s, %s)"
            ).format(sql.Identifier(self.table_name))
            with self.connection.transaction():
                with self.connection.cursor() as cursor:
                    cursor.executemany(query, rows)
            self.messages.extend(messages)

    def clear(self) -> None:
        """Delete all messages for the current session."""
        query = sql.SQL("DELETE FROM {} WHERE session_id = %s").format(
            sql.Identifier(self.table_name)
        )
        with self.connection.transaction():
            self.connection.execute(query, (self.session_id,))
        self.messages.clear()


# Initialize Chat Model
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
                               client_options=None, 
                               transport=None, 
                               additional_headers=None, 
                               client=None, 
                               async_client=None)

print("Connecting to Supabase PostgreSQL...")
connection: Connection = connect(DATABASE_URL)
try:
    print("Initializing Supabase Chat Message History...")
    chat_history = SupabaseChatMessageHistory(
        session_id=SESSION_ID,
        table_name=TABLE_NAME,
        connection=connection,
    )
    print("Chat History Initialized.")
    print("Current Chat History:", chat_history.messages)
    print("Start chatting with the AI. Type 'exit' to quit.")

    while True:
        human_input = input("User: ")
        if human_input.lower() == "exit":
            break

        chat_history.add_user_message(human_input)

        ai_response = model.invoke(chat_history.messages)
        chat_history.add_ai_message(str(ai_response.content))

        print(f"AI: {ai_response.content}")
finally:
    connection.close()
