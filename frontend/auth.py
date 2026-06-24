"""用户认证配置"""

ACCOUNTS = {
    "doctor": {"password": "123456", "role": "doctor", "display_name": "医生"},
    "patient": {"password": "123456", "role": "patient", "display_name": "患者"},
}


def verify_login(username: str, password: str) -> dict | None:
    user = ACCOUNTS.get(username.strip())
    if user and user["password"] == password:
        return {"username": username.strip(), "role": user["role"], "display_name": user["display_name"]}
    return None


def get_registered_patient_accounts() -> list[str]:
    """系统已注册的患者端登录账号"""
    return sorted(
        u for u, info in ACCOUNTS.items() if info["role"] == "patient"
    )
