"""Quick test: pick the right greeting given a simulated customer."""
from conbini_robot.dialog.greeting_policy import choose_greeting

if __name__ == "__main__":
    print(choose_greeting(age_bracket="adult", time_of_day="morning", lang_conf={"en": 0.9, "ja": 0.1}))
