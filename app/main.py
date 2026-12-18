"""Streamlit entry point for Intelligent Voice Analyzer."""

import html
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
src = PROJECT_ROOT / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

from iva.audio import (
    extract_features,
    load_audio_bytes,
    normalize_audio,
    prepare_audio,
    validate_audio_duration,
    validate_human_voice,
)
from iva.inference import Analyzer
from iva.result_format import format_gender_prediction, format_speaker_prediction

st.set_page_config(page_title="Intelligent Voice Analyzer", page_icon="🎙️", layout="wide")
st.title("Intelligent Voice Analyzer")
st.caption("Akustik sinyal analizi ile cinsiyet ve konuşmacı tahmini")

if "latest_features" not in st.session_state:
    st.session_state.latest_features = None
if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None
if "latest_sample_rate" not in st.session_state:
    st.session_state.latest_sample_rate = None
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_result_model" not in st.session_state:
    st.session_state.latest_result_model = None
if "transfer_button_visible" not in st.session_state:
    st.session_state.transfer_button_visible = True

with st.sidebar:
    st.header("Model Dosyaları")
    gender_model = st.text_input("Cinsiyet modeli", "models/gender_model.joblib")
    speaker_model = st.text_input("Konuşmacı modeli", "models/speaker_model.joblib")
    st.divider()

analyzer = Analyzer(PROJECT_ROOT / gender_model, PROJECT_ROOT / speaker_model)

st.sidebar.subheader("Model Kontrolü")
if st.sidebar.button("Modelleri Kontrol Et"):
    gender_check, speaker_check = analyzer.check_models()
    if gender_check.loaded:
        st.sidebar.success(gender_check.message)
    else:
        st.sidebar.error(gender_check.message)
    if speaker_check.loaded:
        st.sidebar.success(speaker_check.message)
    else:
        st.sidebar.error(speaker_check.message)

st.sidebar.caption("Kontrol 80 boyutlu örnek özelliklerle hafif tahmin testi yapar.")

def reset_query() -> None:
    st.session_state.latest_features = None
    st.session_state.latest_audio = None
    st.session_state.latest_sample_rate = None
    st.session_state.latest_result = None
    st.session_state.latest_result_model = None
    st.session_state.model_choice = "Cinsiyet modeli"
    st.session_state.pop("uploaded_audio", None)
    st.session_state.pop("microphone_recording", None)
    st.session_state.transfer_button_visible = True


def run_selected_model(selected_model: str) -> None:
    features = st.session_state.latest_features
    if features is None:
        st.warning("Önce bir ses kaydı veya dosyası analiz edin.")
        return

    if selected_model == "Cinsiyet modeli":
        prediction = analyzer.predict_gender(features)
    else:
        prediction = analyzer.predict_speaker(features)

    st.session_state.latest_result = prediction
    st.session_state.latest_result_model = selected_model


def transfer_selected_model(selected_model: str) -> None:
    st.session_state.transfer_button_visible = False
    run_selected_model(selected_model)
    st.session_state.transfer_button_visible = True


def analyze_audio(raw_audio: np.ndarray, sample_rate: int, selected_model: str) -> None:
    try:
        raw_audio, sample_rate = prepare_audio(raw_audio, sample_rate)
        validate_human_voice(raw_audio, sample_rate)
        audio = normalize_audio(raw_audio)
        validate_audio_duration(audio, sample_rate)

        features = extract_features(audio, sample_rate)
        if not np.all(np.isfinite(features)):
            raise ValueError("Ses özellikleri geçersiz sayısal değerler içeriyor.")

        st.session_state.latest_features = features
        st.session_state.latest_audio = audio
        st.session_state.latest_sample_rate = sample_rate
    except Exception as exc:  # noqa: BLE001 - UI sınırında beklenmeyen girdiler kullanıcıya gösterilir
        st.error(f"Ses analiz edilemedi: {exc}")
        return

    run_selected_model(selected_model)


def callback_analyze_uploaded(data: np.ndarray, sample_rate: int, selected_model: str) -> None:
    analyze_audio(data, sample_rate, selected_model)


def callback_analyze_microphone(data: np.ndarray, sample_rate: int, selected_model: str) -> None:
    analyze_audio(data, sample_rate, selected_model)


def render_result_card(formatted, confidence: float) -> None:
    """Render a prominent, styled result card with confidence."""
    determined = formatted.title != "Belirlenemedi"
    accent = "#1b9e77" if determined else "#d97706"
    background = "#ecfdf5" if determined else "#fff7ed"
    title = html.escape(formatted.title)
    confidence_text = f"%{confidence * 100:.1f}" if confidence > 0 else "Yok"
    detail = html.escape(formatted.detail) if formatted.detail else ""

    st.markdown(
        f"""
        <div style="border-left: 8px solid {accent}; background: {background};
                    border-radius: 14px; padding: 18px 22px; margin: 12px 0 18px 0;
                    box-shadow: 0 4px 16px rgba(15,23,42,0.10);">
            <div style="font-size: 0.82rem; font-weight: 700; color: {accent};
                        letter-spacing: 0.08em; text-transform: uppercase;">Tahmin sonucu</div>
            <div style="font-size: 2.35rem; font-weight: 800; color: #0f172a;
                        line-height: 1.15; margin: 4px 0 8px 0;">{title}</div>
            <div style="font-size: 1.05rem; color: #334155; font-weight: 600;
                        margin-bottom: 6px;">Başarı oranı: {confidence_text}</div>
            {f'<div style="font-size: 1rem; color: #475569;">{detail}</div>' if detail else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


if st.session_state.latest_result is not None:
    result = st.session_state.latest_result
    result_model = st.session_state.latest_result_model

    st.subheader("Tahmin Sonucu")
    if result_model == "Cinsiyet modeli":
        if result.label in {"Model yüklenmedi", "Tahmin boş döndü"} or result.label.startswith("Tahmin hatası:"):
            st.metric("Cinsiyet Tahmini", result.label)
        else:
            formatted = format_gender_prediction(result.label, result.confidence)
            render_result_card(formatted, result.confidence)
        transfer_label = "Aynı sesi Konuşmacı modeline gönder"
        transfer_model = "Konuşmacı modeli"
        transfer_key = "transfer_to_speaker"
    else:
        if result.label in {"Model yüklenmedi", "Tahmin boş döndü"} or result.label.startswith("Tahmin hatası:"):
            st.metric("Konuşmacı Tahmini", result.label)
        else:
            formatted = format_speaker_prediction(result.label, result.confidence)
            render_result_card(formatted, result.confidence)
        transfer_label = "Aynı sesi Cinsiyet modeline gönder"
        transfer_model = "Cinsiyet modeli"
        transfer_key = "transfer_to_gender"

    if st.session_state.transfer_button_visible and st.button(
        transfer_label,
        type="primary",
        key=transfer_key,
        on_click=transfer_selected_model,
        args=(transfer_model,),
    ):
        pass

    if st.session_state.latest_audio is not None:
        audio = st.session_state.latest_audio
        sample_rate = st.session_state.latest_sample_rate
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.plot(np.linspace(0, len(audio) / sample_rate, len(audio)), audio)
        ax.set_xlabel("Zaman (sn)")
        ax.set_ylabel("Genlik")
        ax.set_title("Ses Dalga Formu")
        ax.grid(alpha=0.25)
        st.pyplot(fig, clear_figure=True, use_container_width=False)

    if st.button("Yeni sorgu", type="secondary", key="new_query"):
        reset_query()
        st.rerun()

else:
    st.subheader("Tahmin Modeli")
    model_choice = st.radio(
        "Hangi model kullanılsın?",
        options=["Cinsiyet modeli", "Konuşmacı modeli"],
        horizontal=True,
        key="model_choice",
    )

    st.divider()
    tab_upload, tab_mic = st.tabs(["Dosya Yükleme", "Ses Kaydı"])

    with tab_upload:
        uploaded = st.file_uploader(
            "WAV veya ses dosyası seçin",
            type=["wav", "mp3", "ogg", "flac"],
            key="uploaded_audio",
        )
        if uploaded:
            try:
                data, sr = load_audio_bytes(uploaded.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.audio(uploaded.getvalue())
                if st.button(
                    "Ses Dosyasını Analiz Et",
                    type="primary",
                    key="analyze_uploaded_file",
                    on_click=callback_analyze_uploaded,
                    args=(data, sr, model_choice),
                ):
                    pass

    with tab_mic:
        st.info("Mikrofon kaydı için tarayıcı ve Streamlit sürümünüzün desteklediğinden emin olun.")
        recorded = st.audio_input("Mikrofon ile konuşma kaydı", key="microphone_recording")
        if recorded:
            try:
                data, sr = load_audio_bytes(recorded.getvalue())
            except ValueError as exc:
                st.error(f"Mikrofon kaydı okunamadı: {exc}")
            else:
                st.audio(recorded)
                if st.button(
                    "Kaydı Analiz Et",
                    type="primary",
                    key="analyze_microphone_recording",
                    on_click=callback_analyze_microphone,
                    args=(data, sr, model_choice),
                ):
                    pass
