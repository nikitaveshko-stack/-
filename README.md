from flask import Flask, render_template, request, jsonify
import json
import os
import spacy
import torch
import torchaudio
import io
import numpy as np
from gtts import gTTS
import base64
import logging
import time

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Глобальные переменные для хранения модели
silero_model = None
silero_speakers = None
available_voices = {
    'male_young': 'aidar',
    'male_old': 'eugene', 
    'female_young': 'baya',
    'female_old': 'xenia',
    'villain': 'aidar',
    'neutral': 'aidar'
}

# Загружаем модель spaCy
try:
    nlp = spacy.load("ru_core_news_sm")
    print("✅ Модель spaCy 'ru_core_news_sm' загружена успешно!")
except Exception as e:
    print(f"❌ Ошибка загрузки модели spaCy: {e}")
    exit()

# Функция для загрузки конфигурационного файла
def load_config(file_path):
    """Пытается загрузить и распарсить JSON-файл."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        print(f"✅ Файл {os.path.basename(file_path)} загружен успешно!")
        return data
    except FileNotFoundError:
        print(f"❌ ОШИБКА: Файл {file_path} не найден! Проверьте путь и имя файла.")
    except json.JSONDecodeError as e:
        print(f"❌ ОШИБКА: Файл {os.path.basename(file_path)} содержит ошибки в формате JSON!")
        print(f"    Подробнее: {e}")
    return None

# Функция для чтения книги из файла
def read_book(book_path):
    """Читает содержимое текстового файла и возвращает его как строку."""
    encodings = ['utf-8', 'cp1251', 'iso-8859-1', 'windows-1252']
    
    for encoding in encodings:
        try:
            with open(book_path, 'r', encoding=encoding) as file:
                content = file.read()
            
            if not content.strip():
                print(f"⚠️ Файл прочитан, но он пустой")
                return None
                
            print(f"✅ Файл прочитан успешно в кодировке {encoding}")
            print(f"📄 Размер содержимого: {len(content)} символов")
            return content
            
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"❌ Ошибка при чтении файла {book_path}: {e}")
            return None
    
    print(f"❌ Не удалось прочитать файл {book_path} ни в одной из поддерживаемых кодировок")
    return None

# Функция для анализа текста с помощью spaCy
def analyze_text_with_spacy(text):
    """Анализирует текст с помощью spaCy, извлекает предложения и именованные сущности."""
    print("🔍 Анализирую текст с помощью spaCy...")
    
    doc = nlp(text)
    
    # Извлекаем предложения
    sentences = [sent.text for sent in doc.sents]
    
    # Извлекаем именованные сущности (имена людей)
    characters = []
    for ent in doc.ents:
        if ent.label_ == "PER":
            if ent.text not in characters:
                characters.append(ent.text)
    
    return sentences, characters

# Загружаем конфигурационные файлы
def load_configs():
    configs = {}
    config_files = {
        'emotions': 'configs/emotions.json',
        'genders': 'configs/genders.json',
        'races': 'configs/races.json',
        'age_categories': 'configs/age_categories.json',
        'environments': 'configs/environments.json',
        'scenes': 'configs/scenes.json'
    }
    
    for key, path in config_files.items():
        try:
            with open(path, 'r', encoding='utf-8') as f:
                configs[key] = json.load(f)
            print(f"✅ Загружен {key}")
        except Exception as e:
            print(f"❌ Ошибка загрузки {key}: {e}")
            configs[key] = {}
    
    return configs

# Функция для применения эффектов к голосу
def apply_voice_effects(audio_array, voice_type):
    """Применяет эффекты к аудио в зависимости от типа голоса"""
    if voice_type != 'villain':
        return audio_array
    
    try:
        # Эффекты для голоса злодея
        # 1. Понижение тона
        audio_array = audio_array * 0.7
        
        # 2. Добавление дисторшна
        audio_array = np.tanh(audio_array * 2.0)
        
        # 3. Добавление реверберации
        reverb = np.zeros_like(audio_array)
        delay = 4000  # Уменьшенная задержка для оптимизации
        decay = 0.3
        
        # Векторизованная реализация реверберации
        if len(audio_array) > delay:
            reverb[delay:] = audio_array[:-delay] * decay
            audio_array = audio_array + reverb
        
        # Нормализация
        max_val = np.max(np.abs(audio_array))
        if max_val > 0:
            audio_array = audio_array / max_val * 0.8  # Снижаем громкость
            
    except Exception as e:
        logger.error(f"Ошибка при обработке эффектов голоса: {e}")
    
    return audio_array

# Fallback на gTTS
def generate_audio_fallback(text):
    """Fallback на gTTS если Silero не работает"""
    try:
        tts = gTTS(text=text, lang='ru')
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
        
        return {
            "audio": f"data:audio/mp3;base64,{audio_base64}",
            "text": text,
            "voice_used": "gtts_fallback"
        }
    except Exception as e:
        logger.error(f"Ошибка в gTTS fallback: {e}")
        return {"error": "Ошибка при генерации аудио"}

# Предзагрузка модели Silero TTS
def preload_silero_model():
    """Предварительно загружает модель Silero TTS"""
    global silero_model, silero_speakers
    
    try:
        logger.info("🔊 Предзагрузка модели Silero TTS...")
        device = torch.device('cpu')
        torch.set_num_threads(4)
        
        # Загрузка модели
        model, example_text = torch.hub.load(
            repo_or_dir='snakers4/silero-models',
            model='silero_tts',
            language='ru',
            speaker='v3_1_ru'
        )
        model.to(device)
        
        # Доступные голоса
        silero_speakers = ['aidar', 'baya', 'kseniya', 'xenia', 'random']
        
        # Пробная генерация
        audio = model.apply_tts(
            text="Тестовое сообщение",
            speaker='aidar',
            sample_rate=48000,
            put_accent=True,
            put_yo=True
        )
        
        silero_model = model
        logger.info("✅ Модель Silero TTS успешно загружена")
        return True
        
    except Exception as e:
        logger.error(f"❌ Ошибка при загрузке модели Silero: {e}")
        silero_model = None
        return False

# API для генерации аудио
@app.route('/api/generate_audio', methods=['POST'])
def generate_audio():
    data = request.json
    text = data.get('text', '')
    voice_type = data.get('voice_type', 'aidar')
    
    if not text:
        return jsonify({"error": "Текст не предоставлен"}), 400
    
    # Ограничение длины текста для производительности
    if len(text) > 500:
        text = text[:500] + "..."  # Обрезаем слишком длинный текст
    
    # Используем Silero если доступен
    if silero_model is not None:
        try:
            speaker = available_voices.get(voice_type, 'aidar')
            
            # Генерация аудио
            audio = silero_model.apply_tts(
                text=text,
                speaker=speaker,
                sample_rate=48000,
                put_accent=True,
                put_yo=True
            )
            
            # Конвертируем в numpy array для обработки
            audio_np = audio.numpy()
            
            # Применяем эффекты если нужно
            if voice_type == 'villain':
                audio_np = apply_voice_effects(audio_np, voice_type)
                audio = torch.from_numpy(audio_np)
            
            # Конвертируем в bytes
            audio_buffer = io.BytesIO()
            torchaudio.save(audio_buffer, audio.unsqueeze(0), 48000, format='wav')
            audio_buffer.seek(0)
            
            # Кодируем аудио в base64
            audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
            
            return jsonify({
                "audio": f"data:audio/wav;base64,{audio_base64}",
                "text": text,
                "voice_used": speaker
            })
            
        except Exception as e:
            logger.error(f"Ошибка при генерации аудио с Silero TTS: {e}")
            # Fallback на gTTS
            result = generate_audio_fallback(text)
            if "error" in result:
                return jsonify(result), 500
            return jsonify(result)
    
    else:
        # Используем gTTS как fallback
        logger.warning("Модель Silero не загружена, используем gTTS")
        result = generate_audio_fallback(text)
        if "error" in result:
            return jsonify(result), 500
        return jsonify(result)

# Главная страница
@app.route('/')
def index():
    return render_template('index.html')

# API для получения списка книг
@app.route('/api/books', methods=['GET'])
def get_books():
    books_path = "books"
    if not os.path.exists(books_path):
        return jsonify([])
    
    books = [f for f in os.listdir(books_path) if f.endswith('.txt')]
    return jsonify(books)

# API для анализа книги
@app.route('/api/analyze/<book_name>', methods=['GET'])
def analyze_book(book_name):
    book_path = os.path.join("books", book_name)
    
    if not os.path.exists(book_path):
        return jsonify({"error": "Книга не найдена"}), 404
    
    # Читаем и анализируем книгу
    content = read_book(book_path)
    if not content:
        return jsonify({"error": "Не удалось прочитать книгу"}), 500
    
    sentences, characters = analyze_text_with_spacy(content)
    
    # Формируем ответ с результатами анализа
    result = {
        "book_name": book_name,
        "content": content,
        "sentences": sentences,
        "characters": characters,
        "stats": {
            "characters_count": len(content),
            "sentences_count": len(sentences),
            "characters_found": len(characters)
        }
    }
    
    return jsonify(result)

if __name__ == '__main__':
    # Загружаем конфиги при запуске
    configs = load_configs()
    app.config['CONFIGS'] = configs
    
    # Предзагружаем модель Silero
    preload_silero_model()
    
    # Запускаем сервер
    app.run(debug=True, port=5000, threaded=True)
