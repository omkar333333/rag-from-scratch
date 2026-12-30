# Python Basics for AI Engineering

Python uses dynamic typing, meaning values carry their type rather than variable names.
Core types include int, float, str, bool, and None. Always convert strings from input()
or environment variables before running math.

Use f-strings to assemble clean prompt templates and format metrics like cost or accuracy.
Dictionaries represent JSON-like LLM payloads; always use .get(key, default) on optional
fields to prevent KeyError crashes.
