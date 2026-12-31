# Changelog

## 0.1.1

- **Fairer judge:** it reads the debate in both speaker orders. If the winner changes, the verdict is a tie with `order_sensitive=True`. Turn it off with `Judge(both_orders=False)` or `--single-pass-judge`.
- **Default models updated:** the 0.1.0 defaults for Gemini and Anthropic had been shut down, and OpenAI's shuts down in January 2027.
- **Claude works again:** 0.1.0 always sent `temperature`, which the current Anthropic SDK no longer accepts.
- **Temperature** is only sent when you set it. Some current models reject it.
- Verdict parsing handles Markdown, equal scores, "neither", and names that contain each other.
- README: how to run it free with Ollama, and what the tool can't do.

## 0.1.0

- First release.
