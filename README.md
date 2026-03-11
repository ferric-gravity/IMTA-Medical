# Real-Time Voice Medical Triage AI

A low-latency voice AI system that listens to emergency situations, classifies urgency, and provides immediate first-aid instructions using open-source LLMs.

This project demonstrates a **production-style AI inference system** including:

- real-time speech recognition
- LLM model routing
- quantization experiments
- inference serving
- latency benchmarking
- text-to-speech responses

The goal is to simulate how **AI infrastructure for real-time systems** works in practice.

---

# Problem

In emergency situations people often panic and do not know what immediate action to take while waiting for professional medical help.

Examples include:

- choking
- cardiac arrest
- severe bleeding
- poisoning
- burns

This system acts as a **voice triage assistant** that listens to a situation and provides immediate guidance.

Example interaction:

User speaks:

> "My father has chest pain and trouble breathing."

System responds:

> "Call emergency services immediately. Keep him seated and calm. Loosen tight clothing."

---

# System Architecture

The system follows a **low-latency AI pipeline** similar to real production voice assistants.