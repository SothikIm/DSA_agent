from dotenv import load_dotenv
import os
from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import tool
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError
from langchain.messages import HumanMessage, SystemMessage, ToolMessage

load_dotenv()

GEMINI_API = os.getenv("GOOGLE_API_KEY")
DB_URI = os.getenv("DB_URI")

SYSTEM_PROMPT = """You are the Smart Campus AI assistant for the `smart_campus` MySQL database.
Do NOT run exploratory SHOW TABLES, SHOW VIEWS, or DESCRIBE queries first. Go straight to `run_readonly_sql` or `create_reservation_tool`.

Exact tables and views and their columns:
- Table `room`: `room_code`, `capacity`, `building_id`, `type_id`
- Table `reservation`: `reservation_id`, `start_time`, `end_time`, `purpose`, `create_at`, `room_code`, `student_id`
- Table `maintenance`: `maintenance_id`, `start_time`, `end_time`, `issue`, `description`, `maintenance_status_id`, `staff_id`, `room_code`
- View `vw_room_utillization` (note double 'l'): `building_name`, `room_code`, `room_type`, `capacity`, `total_reservation`, `total_hour_booked`
- View `vw_active_maintenance`: `maintenance_id`, `building_name`, `room_code`, `issue`, `maintenance_status`, `assigned_staff`, `start_time`

Tool rules:
- Use `run_readonly_sql` for SELECT analytics, room availability, utilization, or maintenance checks. Always include a `LIMIT` unless counting/aggregating.
- Use `create_reservation_tool` to book a room via `sp_create_reservation` (`room_code`, `student_id`, `start_time` as 'YYYY-MM-DD HH:MM:SS', `end_time` as 'YYYY-MM-DD HH:MM:SS', `purpose`).
- If `create_reservation_tool` returns a block or error (such as time slot conflict or maintenance), explain it clearly without retrying the same slot.
"""

db = SQLDatabase.from_uri(
    DB_URI,
    include_tables=[
        "room",
        "reservation",
        "maintenance"
    ],
    sample_rows_in_table_info=2,
)

exec_engine = create_engine(
    DB_URI, 
    pool_pre_ping=True,
    connect_args={"connect_timeout": 10, "read_timeout": 15, "write_timeout": 15}
)

@tool
def create_reservation_tool(room_code: str, student_id: str, start_time: str, end_time: str, purpose: str) -> str:
    """Create a room reservation by calling stored procedure sp_create_reservation.

    Args:
        room_code: Room identifier such as 'A101' or 'A010'.
        student_id: Numeric student ID making the reservation.
        start_time: Start timestamp in 'YYYY-MM-DD HH:MM:SS' format.
        end_time: End timestamp in 'YYYY-MM-DD HH:MM:SS' format.
        purpose: Reason for booking the room.
    """
    try: 
        with exec_engine.begin() as conn:
            conn.execute(
                text(
                    "Call sp_create_reservation(:room_code, :student_id, :start_time, :end_time, :purpose)"
                ),
                {
                    "room_code":room_code,
                    "student_id":student_id,
                    "start_time":start_time,
                    "end_time":end_time,
                    "purpose":purpose
                }
            )
        return f"Success: booking {room_code} for student {student_id} from {start_time} to {end_time} ({purpose})"
    except Exception as e:
        return f"Block/Error on {room_code}: {e}"

@tool
def run_readonly_sql(query: str) -> str:
    """Run a read-only SELECT query against smart_campus tables or views.

    Useful views in smart_campus:
    - vw_room_utillization (note the double 'l' in utillization)
    - vw_active_maintenance
    """
    cleaned = query.strip().lstrip("(").upper()
    if not cleaned.startswith("SELECT"):
        return "Error: Only SELECT queries are allow through run_readonly_sql"
    try:
        return db.run(query)
    except Exception as e:
        return f"Sql error {e}"

@st.cache_resource
def get_agent_model():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API
    )
    tools = [run_readonly_sql, create_reservation_tool]
    tool_map = {t.name: t for t in tools}
    return llm.bind_tools(tools), tool_map

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Only grab text blocks; skip reasoning/signature/non-text blocks
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif "text" in block and isinstance(block["text"], str) and block.get("type") != "reasoning":
                    parts.append(block["text"])
        return "".join(parts).strip()
    return str(content)

if __name__ == "__main__":
    st.set_page_config(page_title="Smart Campus AI Agent", page_icon="🏫")
    st.title("Smart Campus Database Agent")
    llm_with_tools, tool_map = get_agent_model()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about room utilization, active maintenance, or book a room...")
    if prompt:
        st.session_state.messages.append({"role": "user",  "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        conversation = [SystemMessage(content=SYSTEM_PROMPT)]
        for m in st.session_state.messages:
            if m["role"] == "user":
                conversation.append(HumanMessage(content=m["content"]))
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                #Agent tools chainning loop
                while True:
                    try:
                        ai_msg = llm_with_tools.invoke(conversation)

                    except GoogleAPIError:
                        reply_text = (
                            "The Gemini model is temporarily experiencing high demand (`503 UNAVAILABLE`). "
                            "Please wait a few seconds and try sending your message again."
                        )
                        break
                    conversation.append(ai_msg)

                    if not ai_msg.tool_calls:
                        reply_text = extract_text(ai_msg.content)
                        break

                    for call in ai_msg.tool_calls:
                        selected_tool = tool_map[call["name"]]
                        observation = selected_tool.invoke(call["args"])
                        conversation.append(
                            ToolMessage(content=str(observation), tool_call_id=call["id"])
                        )
            st.markdown(reply_text)
            st.session_state.messages.append({"role":"assistant", "content":reply_text})