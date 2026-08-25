#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
جدول مسیریابی، به‌صورت تست.
این فایل قلب پروژه است: هر ادعایی که در README می‌کنیم اینجا اثبات می‌شود.
اجرا:  python3 test_routing.py
"""
import plant_advisor_demo as app

CASES = [
    ("سانسوریا موجود دارید؟",                                   "db"),
    ("مونسترا موجود دارید؟",                                    "db-empty"),
    ("هر چند وقت باید آب بدهم؟",                                "kb"),
    ("اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟", "recommend"),
    ("چه گیاهی پیشنهاد می‌کنید؟",                               "ask"),
    ("قیمت دلار فردا چقدر می‌شود؟",                             "out-of-scope"),
    ("پایتخت فرانسه کجاست؟",                                    "out-of-scope"),
    ("کدام گیاه برای گربه سمی است؟",                            "kb"),
    ("قیمت سانسوریا چند است؟",                                  "db"),
    ("نور مناسب پتوس چقدر است؟",                                "kb"),
]


def main():
    app.seed()
    kb = app.KnowledgeBase()
    passed = 0
    for q, want in CASES:
        got = app.answer(q, kb)["route"]
        ok = got == want
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {got:<13}(expected {want:<13}) | {q}")
    print(f"\n{passed}/{len(CASES)} passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
