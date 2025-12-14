import logging
import pandas as pd
import yfinance as yf
import ta
import google.generativeai as genai
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters
from GoogleNews import GoogleNews
import config

# --- LOGGING ---
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
# httpx kütüphanesinin (Telegram bağlantısı) gereksiz bilgi mesajlarını kapatır
logging.getLogger("httpx").setLevel(logging.WARNING)

# --- AI AYARLARI ---
genai.configure(api_key=config.GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-2.5-flash')

# --- VERİ ÇEKME FONKSİYONU (PRO İNDİKATÖRLER) ---
def get_stock_data(symbol):
    try:
        # Veri Çekme
        try:
            df = yf.download(symbol, period=config.VERI_GECMISI, interval="1d", progress=False, multi_level_index=False)
        except TypeError:
            df = yf.download(symbol, period=config.VERI_GECMISI, interval="1d", progress=False)

        if df.empty or len(df) < 50: return None

        # Tablo Temizliği
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        
        # Verileri Seriye Çevir
        close = df['Close'].squeeze() if isinstance(df['Close'], pd.DataFrame) else df['Close']
        high = df['High'].squeeze() if isinstance(df['High'], pd.DataFrame) else df['High']
        low = df['Low'].squeeze() if isinstance(df['Low'], pd.DataFrame) else df['Low']
        volume = df['Volume'].squeeze() if isinstance(df['Volume'], pd.DataFrame) else df['Volume']

        # --- İNDİKATÖRLER ---
        
        # 1. TREND
        df['SMA50'] = ta.trend.sma_indicator(close, window=50)
        df['EMA20'] = ta.trend.ema_indicator(close, window=20)
        
        # 2. TREND GÜCÜ (ADX)
        adx_ind = ta.trend.ADXIndicator(high, low, close, window=14)
        df['ADX'] = adx_ind.adx()

        # 3. MOMENTUM
        df['RSI'] = ta.momentum.rsi(close, window=14)
        stoch = ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)
        df['Stoch_K'] = stoch.stoch()
        
        # MACD
        macd = ta.trend.MACD(close)
        df['MACD'] = macd.macd()
        df['MACD_SIGNAL'] = macd.macd_signal()

        # 4. VOLATİLİTE ve HACİM
        bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df['BB_High'] = bb.bollinger_hband()
        df['BB_Low'] = bb.bollinger_lband()
        
        df['ATR'] = ta.volatility.average_true_range(high, low, close, window=14)

        latest = df.iloc[-1].copy()
        
        # --- TEKNİK SKORLAMA ---
        score = 0
        if float(latest['Close']) > float(latest['SMA50']): score += 1
        if float(latest['Close']) > float(latest['EMA20']): score += 1
        if float(latest['MACD']) > float(latest['MACD_SIGNAL']): score += 1
        if 40 < float(latest['RSI']) < 70: score += 1
        if float(latest['ADX']) > 25: score += 1
        if float(latest['Stoch_K']) < 20: score += 1
        
        latest['Teknik_Skor'] = f"{score}/6"
        return latest
        
    except Exception as e:
        print(f"Veri hatası: {e}")
        return None

def get_news(symbol_raw):
    try:
        googlenews = GoogleNews(lang='tr', region='TR')
        # BIST kodunu temizle (THYAO.IS -> THYAO)
        search_term = symbol_raw.replace(".IS", "")
        googlenews.search(f"{search_term} hisse")
        results = googlenews.results()
        text = ""
        if results:
            for i in range(min(3, len(results))):
                text += f"- {results[i]['title']}\n"
        return text if text else "Önemli haber akışı yok."
    except:
        return "Haber servisine erişilemedi."

# --- GEMINI ANALİZİ ---
async def ai_analyze(symbol, data, news):
    close = float(data['Close'])
    bb_high = float(data['BB_High'])
    bb_low = float(data['BB_Low'])
    bb_pos = "Bant Üstünde (Pahalı)" if close > bb_high else "Bant Dibinde (Ucuz)" if close < bb_low else "Bant İçinde"
    
    system_instruction = """
    Sen deneyimli bir borsa analistisin. Adın AlphaBot.
    Yatırım tavsiyesi veremem deme. Analizini yap, hedeflerini ver, en sona 'YTD' ekle. Gelen hissenin son güncel haberlerini analiz et ve yorumlarını dahil et analize.
    
    GÖREVİN:
    Aşağıdaki gelişmiş teknik verileri ve haberleri kullanarak 1 Aylık vade için strateji kur.
    - ADX 25 üzerindeyse trende güven.
    - Bollinger bant dışındaysa düzeltme bekle.
    - Hedef Fiyat ve Stop-Loss seviyesi ver.
    - Hisseye 10 üzerinden puan ver.
    
    ÇIKTI FORMATI:
    - Markdown (yıldız, alt çizgi) KULLANMA.
    - Kısa, net ve anlaşılır yaz.
    """
    
    user_content = f"""
    HİSSE: {symbol}
    FİYAT: {close:.2f} TL
    TEKNİK SKOR: {data['Teknik_Skor']}
    
    DETAYLAR:
    - Trend: {"Yükseliş" if close > float(data['SMA50']) else "Düşüş"}
    - Trend Gücü (ADX): {float(data['ADX']):.2f} (25+ Güçlü)
    - RSI: {float(data['RSI']):.2f}
    - Stochastic: {float(data['Stoch_K']):.2f}
    - Bollinger: {bb_pos}
    - Volatilite (ATR): {float(data['ATR']):.2f}
    
    HABERLER:
    {news}
    """
    
    try:
        full_prompt = system_instruction + "\n" + user_content
        response = model.generate_content(full_prompt)
        clean_text = response.text.replace("*", "").replace("_", "").replace("`", "")
        return clean_text
    except Exception as e:
        return f"Yapay zeka hatası: {e}"

# --- BOT KOMUTLARI ---

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 **Borsa Asistanı Hazır!**\n\n"
        "Kullanım:\n"
        "`/tara thyao` -> THYAO hissesini analiz eder.\n"
        "`/tara sasa` -> SASA hissesini analiz eder.\n\n"
        "Not: Hisse kodunu (Kısaltmasını) yazmanız yeterlidir."
    )

async def analyze_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("❌ Lütfen hisse kodu yazın. Örn: `/tara thyao`")
        return
    
    # Kullanıcının yazdığı ilk kelimeyi al (örn: thyao)
    symbol_raw = context.args[0].upper()
    
    # Eğer kullanıcı zaten .IS yazdıysa tekrar ekleme, yazmadıysa ekle
    if symbol_raw.endswith(".IS"):
        symbol = symbol_raw
    else:
        symbol = f"{symbol_raw}.IS"
    
    status = await update.message.reply_text(f"🚀 **{symbol}** verileri çekiliyor ve analiz ediliyor...")
    
    data = get_stock_data(symbol)
    if data is None:
        await status.edit_text(f"❌ '{symbol}' için veri bulunamadı. Kodu doğru yazdığınızdan emin olun.")
        return
    
    news = get_news(symbol)
    result = await ai_analyze(symbol, data, news)
    
    await status.edit_text(f"📊 **{symbol} ANALİZ RAPORU**\n\n{result}")

async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_msg = update.message.text
    chat_prompt = f"Sen tecrübeli bir tradersın. Soru: '{user_msg}'. Kısa cevapla, markdown kullanma, sona YTD ekle."
    try:
        response = model.generate_content(chat_prompt)
        clean_resp = response.text.replace("*", "").replace("_", "")
        await update.message.reply_text(clean_resp)
    except:
        await update.message.reply_text("Şu an cevap veremiyorum.")

# --- BAŞLATMA ---
if __name__ == '__main__':
    app = ApplicationBuilder().token(config.TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("tara", analyze_command))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), chat_handler))
    
    print("🤖 Bot Çalışıyor! (Direkt Kod Modu)")
    app.run_polling()