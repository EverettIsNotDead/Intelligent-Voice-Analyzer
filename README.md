# Intelligent Voice Analyzer (IVA)

Intelligent Voice Analyzer; ses dosyası veya mikrofon kaydı üzerinden cinsiyet tahmini ve bireysel konuşmacı tanıma yapmayı amaçlayan Python ve Streamlit tabanlı bir ses analizi uygulamasıdır.

## Özellikler

- WAV, MP3, OGG ve FLAC ses dosyası yükleme
- Tarayıcı üzerinden mikrofon kaydı
- Ses dosyalarını mono ve 16 kHz'e dönüştürme
- Sessizlik kırpma ve genlik normalizasyonu
- 40 MFCC katsayısından 80 boyutlu özellik çıkarma
- Ayrı cinsiyet veya konuşmacı modeli seçimi
- Aynı ses özelliklerini diğer modele tek tıkla gönderme
- Cinsiyet sonuçlarını Türkçe olarak gösterme: Erkek veya Kadın
- Konuşmacı tahmini gösterme
- Cinsiyet için %80, konuşmacı için %65 güven eşiği
- Belirlenemedi sonucu ve en yakın tahmin bilgisi
- Başarı oranını renkli tahmin kartında gösterme
- Ses dalga formu görselleştirme
- Model dosyası yükleme, `.predict()` ve 80 özellikli tahmin testi
- Boş, bozuk, çok kısa, sessiz veya NaN/Inf içeren kayıtları reddetme
- Yeni sorgu ile tüm sonuç ve dosya durumlarını sıfırlama

## Gereksinimler

- Python 3.10 veya üzeri
- Mikrofon için tarayıcı izinleri
- Eğitilmiş cinsiyet veya konuşmacı Joblib modeli
- Linux, macOS veya Windows ortamı

## Kurulum

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Çalıştırma

```bash
streamlit run app/main.py
```

Uygulama varsayılan olarak `http://localhost:8501` adresinde açılır.

## Model Dosyaları

Beklenen varsayılan dosyalar:

```text
models/gender_model.joblib
models/speaker_model.joblib
```

Modellerin kullanılabilmesi için:

- `joblib.load()` ile yüklenebilmeleri
- `.predict()` yönteminin bulunması
- Girdi olarak `(1, 80)` boyutlu MFCC özellikleri beklemeleri
- Eğitimde kullanılan aynı mono, 16 kHz, sessizlik kırpma ve MFCC standardına uygun olmaları
- İsteğe bağlı olarak olasılık değeri için `.predict_proba()` desteğinin bulunması gerekir

Arayüzdeki **Modelleri Kontrol Et** düğmesi dosyanın yüklenmesini, tahmin nesnesini ve 80 boyutlu örnek tahminini kontrol eder.

## Tahmin Sonuçları

Cinsiyet modelinde:

- Başarı oranı `%80` ve üzeri: Erkek veya Kadın
- Başarı oranı `%80` altında: Belirlenemedi

Konuşmacı modelinde:

- Başarı oranı `%65` ve üzeri: Konuşmacı adı
- Başarı oranı `%65` altında: Belirlenemedi

Belirlenemedi durumunda en yakın tahmin ve oran ayrıca gösterilir.

## Kullanım

1. Cinsiyet veya Konuşmacı modelini seçin.
2. Ses dosyası yükleyin veya mikrofon kaydı alın.
3. **Ses Dosyasını Analiz Et** veya **Kaydı Analiz Et** düğmesine basın.
4. Renkli tahmin kartını, başarı oranını ve ses dalga formunu görüntüleyin.
5. İsteğe bağlı olarak aynı sesi diğer modele tek tıkla gönderin.
6. **Yeni sorgu** düğmesiyle mevcut ses ve sonuçları temizleyin.

## Ses İşleme Akışı

```text
Dosya veya mikrofon girdisi
            |
            v
Ses dosyasını okuma ve hata kontrolü
            |
            v
Mono dönüşümü
            |
            v
16 kHz yeniden örnekleme
            |
            v
Sessizlik kırpma ve genlik normalizasyonu
            |
            v
40 MFCC katsayısı çıkarımı
            |
            v
40 ortalama + 40 standart sapma
            |
            v
80 boyutlu özellik vektörü
            |
            v
Seçilen cinsiyet veya konuşmacı modeli
```

Girdiler boş dosya, bozuk codec, NaN/Inf, yanlış boyut, geçersiz örnekleme hızı, 0.5 saniyenin altındaki süre veya sessizlik durumlarına karşı kontrol edilir.

## Veri Kümesi Hazırlama

`build_dataset.py` modeli eğitmez; ham seslerden eğitim veri kümesi üretir.

```bash
python src/iva/build_dataset.py
```

Varsayılan çıktı:

```text
data/features/dataset.npz
```

Dataset dosyası eğitim için `X`, `speaker_id`, `gender`, `file_id`, `processed_path` ve `sample_rate` alanlarını içerir.

## Proje Yapısı

```text
app/
  main.py                 Streamlit arayüzü

src/iva/
  __init__.py             Paket tanımı
  audio.py                Ses okuma, ön işleme ve MFCC çıkarımı
  build_dataset.py        Eğitim veri seti oluşturma
  convert_to_wav.py       FFmpeg ile WAV dönüştürme
  inference.py            Model yükleme ve tekli tahmin arabirimi
  result_format.py        Sonuç eşikleri ve Türkçe cinsiyet biçimi

models/
  gender_model.joblib     Cinsiyet modeli
  speaker_model.joblib    Konuşmacı modeli

data/
  raw/                    Ham ses verileri
  processed/              İşlenmiş ses verileri
  features/               Dataset NPZ çıktısı
  wav_raw/                Dönüştürülmüş WAV kayıtları

tests/
  test_audio.py
  test_inference.py
  test_inference_diagnostics.py
  test_model_selection.py
  test_result_format.py

pyproject.toml            Paket ve bağımlılık yapılandırması
.gitignore                Git dışlama kuralları
```

## Test ve Kod Kalitesi

```bash
pytest -q
ruff check app/main.py src/iva/audio.py src/iva/inference.py src/iva/result_format.py tests
```

## Bilinen Sınırlar

- Model doğruluğu eğitilen veri kümesi ve model kalitesine bağlıdır.
- `build_dataset.py` veri hazırlama aracıdır; model eğitimi yapmaz.
- RMS tabanlı insan sesi doğrulaması fonksiyonu mevcut olsa da ana arayüz akışına henüz bağlanmamıştır.
- 5 katlı çapraz doğrulama, confusion matrix ve kapsamlı model metrik raporu otomatik üretilmemektedir.
- Veri artırma, spectral özellik genişletmeleri ve ön eğitilmiş gömme modelleri ana akışta henüz tamamlanmamıştır.
