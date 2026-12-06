"""
PyBot - Rule-based Chatbot using Python
Approach: regex pattern matching + intent classification (standard library only).
Possible extensions: ML intent classifier (scikit-learn), LLM API integration.
Requires Python 3.10+.
"""

import ast
import operator
import random
import re
import datetime


# ─────────────────────────────────────────────
#  Knowledge Base & Patterns
# ─────────────────────────────────────────────

INTENTS = {
    "greeting": {
        "patterns": [r"\bhello\b", r"\bhi\b", r"\bhey\b", r"\bgreetings\b", r"\bgood\s*(morning|evening|afternoon)\b"],
        "responses": [
            "Hello! 👋 How can I assist you today?",
            "Hi there! What can I do for you?",
            "Hey! Great to see you. How can I help?",
        ],
    },
    "farewell": {
        "patterns": [r"\bbye\b", r"\bgoodbye\b", r"\bsee\s+you\b", r"\btake\s+care\b", r"^\s*(quit|exit)\s*[.!]?\s*$"],
        "responses": [
            "Goodbye! Have a wonderful day! 😊",
            "See you later! Take care!",
            "Bye! Feel free to chat anytime.",
        ],
    },
    "thanks": {
        "patterns": [r"\bthank(s| you)\b", r"\bthx\b", r"\bappreciate\b"],
        "responses": [
            "You're welcome! 😊",
            "Happy to help!",
            "Anytime! That's what I'm here for.",
        ],
    },
    "name": {
        "patterns": [r"\bwhat.*(your name)\b", r"\bwho are you\b", r"\bintroduce yourself\b"],
        "responses": [
            "I'm PyBot 🤖 — an AI chatbot built with Python!",
            "My name is PyBot, your friendly Python-powered assistant.",
        ],
    },
    "age": {
        "patterns": [r"\bhow old\b", r"\bwhat.*age\b", r"\bwhen.*born\b", r"\byour age\b"],
        "responses": [
            "I was just created, so I'm brand new! 🎉",
            "Age is just a number — I'm as fresh as the latest Python release!",
        ],
    },
    "time": {
        "patterns": [r"\bwhat.*time\b", r"\bcurrent time\b", r"\btime now\b"],
        "responses": ["__TIME__"],
    },
    "date": {
        "patterns": [r"\bwhat.*date\b", r"\btoday.*date\b", r"\bcurrent date\b", r"\bwhat day\b"],
        "responses": ["__DATE__"],
    },
    "help": {
        "patterns": [r"\bhelp\b", r"\bwhat can you do\b", r"\byour (features|abilities|capabilities)\b"],
        "responses": [
            (
                "I can help you with:\n"
                "  • General conversation 💬\n"
                "  • Answering questions ❓\n"
                "  • Telling the current time & date 🕐\n"
                "  • Basic math calculations 🔢\n"
                "  • Jokes & fun facts 😄\n"
                "  • And much more!\n"
                "Just type anything and I'll do my best to respond."
            )
        ],
    },
    "joke": {
        "patterns": [r"\bjoke\b", r"\bfunny\b", r"\bmake me laugh\b", r"\btell.*joke\b"],
        "responses": [
            "Why do Python programmers prefer dark mode? Because light attracts bugs! 🐛",
            "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads. 🍫",
            "Why did the developer go broke? Because he used up all his cache! 💸",
            "What do you call a programmer from Finland? Nerdic. 😄",
        ],
    },
    "weather": {
        "patterns": [r"\bweather\b", r"\btemperature\b", r"\brain\b", r"\bsunny\b"],
        "responses": [
            "I don't have live weather access, but you can check https://weather.com 🌤️",
            "I can't fetch real-time weather, but a quick Google search will sort you out! ☀️",
        ],
    },
    "fact": {
        "patterns": [r"\bfact\b", r"\bdid you know\b", r"\binteresting\b", r"\btell me something\b"],
        "responses": [
            "🧠 Did you know? Python was named after Monty Python, not the snake!",
            "🌍 Did you know? The first computer bug was an actual bug — a moth found in a relay of the Harvard Mark II computer in 1947.",
            "🤖 Did you know? The term 'Artificial Intelligence' was coined by John McCarthy in 1956.",
            "📱 Did you know? There are more mobile phones on Earth than there are people!",
        ],
    },
    "creator": {
        "patterns": [r"\bwho (made|created|built|developed) you\b", r"\byour creator\b", r"\byour developer\b"],
        "responses": [
            "I was built as an AI/ML project using Python. 🐍",
            "A passionate Python developer created me as part of an AI/ML course project!",
        ],
    },
}

FALLBACK_RESPONSES = [
    "Hmm, I'm not sure I understand. Could you rephrase that? 🤔",
    "Interesting! Tell me more about that.",
    "I'm still learning! Could you ask me something else?",
    "That's a bit beyond my current knowledge. Try asking about jokes, time, date, or math!",
    "I didn't quite catch that. Can you try rephrasing? 😊",
]


# ─────────────────────────────────────────────
#  Core Engine
# ─────────────────────────────────────────────

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_MATH_RE = re.compile(r"(?<![\w.])[\d.()\s+\-*/]*\d\s*[+\-*/]\s*[\d.()\s+\-*/]*\d[\d.()\s]*")
_DATE_RE = re.compile(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b")


def _safe_eval(node):
    """Evaluate an arithmetic AST. Only numbers and + - * / are allowed (no eval())."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


class ChatBot:
    MAX_HISTORY = 200

    def __init__(self, name: str = "PyBot"):
        self.name = name
        self.conversation_history: list[dict] = []
        self.session_start = datetime.datetime.now()
        self.last_intent: str | None = None

    # -- Intent matching -------------------------
    def _match_intent(self, user_input: str) -> str | None:
        """Return the intent with the longest regex match.
        (Fixes the old 'first match wins' bug: 'hey what time is it' -> time.)"""
        text = user_input.lower().strip()
        best, best_len = None, 0
        for intent, data in INTENTS.items():
            for pattern in data["patterns"]:
                m = re.search(pattern, text)
                if m and len(m.group(0)) > best_len:
                    best, best_len = intent, len(m.group(0))
        return best

    # -- Math ------------------------------------
    def _try_math(self, text: str) -> str | None:
        """Safely evaluate arithmetic like '25 * 4', '2+3*4', '-5 + 3', '(2+3)*4'.
        Returns a reply string, or None if the text has no math."""
        cleaned = _DATE_RE.sub(" ", text)  # don't treat 2024-11-24 as subtraction
        m = _MATH_RE.search(cleaned)
        if not m:
            return None
        try:
            result = _safe_eval(ast.parse(m.group(0).strip(), mode="eval"))
        except ZeroDivisionError:
            return "❌ Division by zero is undefined!"
        except (ValueError, SyntaxError):
            return None
        if isinstance(result, float) and result == int(result):
            result = int(result)
        elif isinstance(result, float):
            result = round(result, 4)
        return f"🔢 The answer is: {result}"

    # -- Dynamic response generators -------------
    def _resolve_response(self, intent: str) -> str:
        response = random.choice(INTENTS[intent]["responses"])
        if response == "__TIME__":
            return f"⏰ The current time is {datetime.datetime.now().strftime('%I:%M %p')}."
        if response == "__DATE__":
            return f"📅 Today is {datetime.datetime.now().strftime('%A, %B %d, %Y')}."
        return response

    def _log(self, role: str, message: str) -> None:
        self.conversation_history.append({"role": role, "message": message})
        del self.conversation_history[:-self.MAX_HISTORY]  # keep memory bounded

    # -- Main response method --------------------
    def get_response(self, user_input: str) -> str:
        self.last_intent = None
        if not user_input.strip():
            return "Please type something! I'm listening. 👂"

        self._log("user", user_input)

        math_reply = self._try_math(user_input)
        if math_reply:
            self.last_intent = "math"
            response = math_reply
        else:
            intent = self._match_intent(user_input)
            self.last_intent = intent
            response = (self._resolve_response(intent) if intent
                        else random.choice(FALLBACK_RESPONSES))

        self._log("bot", response)
        return response

    def get_stats(self) -> dict:
        duration = datetime.datetime.now() - self.session_start
        return {
            "total_messages": len(self.conversation_history),
            "session_duration_seconds": int(duration.total_seconds()),
        }


# ─────────────────────────────────────────────
#  CLI Interface
# ─────────────────────────────────────────────

def main():
    bot = ChatBot()
    print("=" * 55)
    print(f"  🤖 Welcome to {bot.name} — Python AI Chatbot")
    print("=" * 55)
    print("  Type 'help' to see what I can do.")
    print("  Type 'quit' or 'bye' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{bot.name}: Goodbye! 👋")
            break

        if not user_input:
            continue

        response = bot.get_response(user_input)
        print(f"{bot.name}: {response}\n")

        # Exit on farewell
        if bot.last_intent == "farewell":
            stats = bot.get_stats()
            print(f"[Session: {stats['total_messages']} messages | {stats['session_duration_seconds']}s]")
            break


if __name__ == "__main__":
    main()
