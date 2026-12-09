from agent import llm
print(llm._complete('Reply with OK', [{'role': 'user', 'content': 'hi'}]))
