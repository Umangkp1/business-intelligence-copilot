"""
auth.py
-------
Minimal, dependency-light authentication for the demo app:
  - Passwords hashed with PBKDF2-HMAC-SHA256 (stdlib hashlib, salted per-user)
  - Stateless session tokens signed with JWT (PyJWT)
  - Users held in memory, same "no real database" philosophy as the dataset
    in main.py - swap USERS for a real users table before shipping this to
    production, and set BI_COPILOT_SECRET to a real secret via environment
    variable rather than the development default below.

A demo account is seeded on startup so the login page works immediately:
    email:    demo@bicopilot.com
    password: demo1234
"""

import hashlib
import os
import time
import uuid
from typing import Optional

import jwt
from fastapi import Header, HTTPException

SECRET_KEY = os.environ.get("BI_COPILOT_SECRET", "dev-secret-change-me-in-production")
TOKEN_TTL_SECONDS = 60 * 60 * 12  # 12 hour session

# In-memory user store: { email: {id, name, email, salt, password_hash} }
USERS: dict = {}


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000).hex()


def create_user(name: str, email: str, password: str) -> dict:
    email = (email or "").strip().lower()
    if not email or "@" not in email:
        raise ValueError("Enter a valid email address.")
    if email in USERS:
        raise ValueError("An account with that email already exists.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    salt = os.urandom(16)
    user = {
        "id": str(uuid.uuid4()),
        "name": (name or "").strip() or email.split("@")[0].title(),
        "email": email,
        "salt": salt,
        "password_hash": _hash_password(password, salt),
    }
    USERS[email] = user
    return user


def verify_user(email: str, password: str) -> Optional[dict]:
    user = USERS.get((email or "").strip().lower())
    if not user:
        return None
    if _hash_password(password, user["salt"]) != user["password_hash"]:
        return None
    return user


def issue_token(user: dict) -> str:
    payload = {
        "sub": user["id"],
        "email": user["email"],
        "name": user["name"],
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid session. Please log in again.")


def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    """FastAPI dependency: require a valid 'Authorization: Bearer <token>' header."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated.")
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_token(token)
    return {"id": payload["sub"], "email": payload["email"], "name": payload["name"]}


def public_user(user: dict) -> dict:
    return {"id": user["id"], "name": user["name"], "email": user["email"]}


def seed_demo_user():
    if "demo@bicopilot.com" not in USERS:
        create_user("Demo Analyst", "demo@bicopilot.com", "demo1234")


seed_demo_user()
