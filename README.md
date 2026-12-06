# 🤖 PyBot — AI Chatbot using Python

## Overview
PyBot is a rule-based AI chatbot built entirely with Python's standard library.
It uses pattern matching (regex) and intent classification to hold conversations.

## Features
- Greetings & farewells
- Time & date queries
- Safe arithmetic with precedence & brackets (e.g., `12 * 7`, `(2+3)*4`) using an AST parser, no `eval()`
- Longest-match intent selection, graceful division-by-zero handling
- Jokes & fun facts
- Help menu
- Conversation history tracking

## How to Run
```bash
python chatbot.py
```
No external packages required! (Python 3.10+)

## Project Structure
```
chatbot/
├── chatbot.py       # Main chatbot engine + CLI
├── requirements.txt # Optional dependencies
└── README.md        # This file
```

## Sample Conversation
```
You: Hello
PyBot: Hi there! What can I do for you?

You: What time is it?
PyBot: ⏰ The current time is 02:30 PM.

You: Tell me a joke
PyBot: Why do Python programmers prefer dark mode? Because light attracts bugs! 🐛

You: 25 * 4
PyBot: 🔢 The answer is: 100

You: bye
PyBot: Goodbye! Have a wonderful day! 😊

```
## Output
![PyBot output](output.jpeg)
