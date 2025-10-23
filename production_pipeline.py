import sqlite3
import time
import logging
import sys
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from google_play_scraper import app, reviews, Sort
import json
from pathlib import Path
import re
from collections import Counter

class ProductionConfig:
    # App settings
    APP_ID = "com.openai.chatgpt"
    APP_NAME = "ChatGPT"
    
    # Database paths
    RAW_DB = "chatgpt_reviews_raw.db"  # Raw reviews
    PRODUCTION_DB = "chatgpt_reviews_production.db"  # filtered reviews
    
    # Scraping settings
    MAX_REVIEWS_PER_RUN = 5000
    BATCH_SIZE = 200
    DELAY_BETWEEN_BATCHES = 2
    CHECK_BACK_HOURS = 24  # For safety margin
    
    # Filtering settings
    MIN_TEXT_LENGTH = 3  # meaningful length
    MIN_WORD_COUNT = 1
    ENABLE_LANGUAGE_FILTER = True  # Filter non-English
    ENABLE_SEMANTIC_FILTER = False 
    
    # Quality thresholds
    VOWEL_RATIO_MIN = 0.20
    VOWEL_RATIO_MAX = 0.65
    WORD_VALIDITY_THRESHOLD = 0.35
    MAX_REPETITION_RATIO = 0.50
    
    # Exclude obvious spam/noise
    SPAM_KEYWORDS = ['0 stars', 'joke', 'haha']
    
    # State management
    STATE_FILE = "pipeline_state.json"
    
    # Logging
    LOG_FILE = "production_pipeline.log"
    LOG_LEVEL = logging.INFO
    
    # Automation
    RUN_INTERVAL_HOURS = 12


# ============================================
# ENHANCED TEXT QUALITY CHECKER
# ============================================

class EnhancedQualityChecker:
    """
    Enhanced quality checker with balanced filtering
    Following advice: don't over-filter
    """
    
    # common words
    COMMON_WORDS = {
        # Basic english
        'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
        'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at',
        'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
        'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what',
        'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me',
        'when', 'make', 'can', 'like', 'time', 'no', 'just', 'him', 'know', 'take',
        'people', 'into', 'year', 'your', 'good', 'some', 'could', 'them', 'see', 'other',
        'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think', 'also',
        'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way',
        'even', 'new', 'want', 'because', 'any', 'these', 'give', 'day', 'most', 'us',
        # App review common words
        'app', 'great', 'best', 'love', 'good', 'bad', 'works', 'working', 'awesome',
        'need', 'needs', 'update', 'please', 'fix', 'amazing', 'perfect', 'thanks',
        'terrible', 'horrible', 'excellent', 'useful', 'helpful', 'easy', 'hard',
        'chatgpt', 'chat', 'gpt', 'ai', 'nice', 'cool', 'fine', 'ok', 'okay',
        # Informal/slang in reviews
        'lol', 'omg', 'wow', 'yes', 'nope', 'yeah', 'yep', 'nah', 'dope', 'lit'
    }
    
    @staticmethod
    def contains_spam_patterns(text: str, config: ProductionConfig) -> bool:
        text_lower = text.lower()
        
        # Check for spam keywords
        for keyword in config.SPAM_KEYWORDS:
            if keyword in text_lower:
                return True
        
        # URLs (Which should be cleaned already, but just to make sure)
        if re.search(r'http[s]?://', text_lower):
            return True
        
        return False
    
    @staticmethod
    def calculate_vowel_ratio(text: str) -> float:
        letters = [c for c in text.lower() if c.isalpha()]
        if not letters:
            return 0
        vowels = [c for c in letters if c in 'aeiou']
        return len(vowels) / len(letters)
    
    @staticmethod
    def has_excessive_repetition(text: str, max_ratio: float) -> bool:
        words = text.lower().split()
        if len(words) < 5:  # Don't penalize very short reviews
            return False
        
        word_counts = Counter(words)
        most_common_count = word_counts.most_common(1)[0][1]
        
        return (most_common_count / len(words)) > max_ratio
    
    @staticmethod
    def calculate_word_validity(text: str, common_words: set) -> float:
        words = text.lower().split()
        if not words:
            return 0
        
        valid = sum(1 for w in words if w in common_words or 
                   (len(w) >= 2 and any(c in 'aeiou' for c in w)))
        
        return valid / len(words)
    
    @staticmethod
    def is_likely_english(text: str) -> bool:
        """
        Simple English detection
        Based on character distribution
        """
        # Remove spaces and punctuation
        alpha_chars = [c for c in text.lower() if c.isalpha()]
        if len(alpha_chars) < 3:
            return True  # Too short to judge, so allow it (could changed but for now this is the approach)
        
        # Check if mostly ASCII letters
        ascii_count = sum(1 for c in alpha_chars if ord('a') <= ord(c) <= ord('z'))
        return (ascii_count / len(alpha_chars)) > 0.85
    
    @staticmethod
    def is_acceptable_quality(text: str, config: ProductionConfig) -> Tuple[bool, str]:

        if not text or len(text.strip()) < config.MIN_TEXT_LENGTH:
            return False, "too_short"
        
        # Spam check
        if EnhancedQualityChecker.contains_spam_patterns(text, config):
            return False, "spam_pattern"
        
        # Language check
        if config.ENABLE_LANGUAGE_FILTER:
            if not EnhancedQualityChecker.is_likely_english(text):
                return False, "non_english"
        
        # Vowel ratio
        vowel_ratio = EnhancedQualityChecker.calculate_vowel_ratio(text)
        if vowel_ratio < config.VOWEL_RATIO_MIN or vowel_ratio > config.VOWEL_RATIO_MAX:
            return False, "abnormal_vowels"
        
        # Excessive repetition
        if EnhancedQualityChecker.has_excessive_repetition(text, config.MAX_REPETITION_RATIO):
            return False, "excessive_repetition"
        
        # Word validity
        word_validity = EnhancedQualityChecker.calculate_word_validity(
            text, EnhancedQualityChecker.COMMON_WORDS
        )
        if word_validity < config.WORD_VALIDITY_THRESHOLD:
            return False, "low_word_validity"
        
        # Passed all checks
        return True, "passed"


# ============================================
# TEXT CLEANING
# ============================================

class TextCleaner:
    
    @staticmethod
    def clean(text: str) -> str:
        if not text:
            return ""
        
        text = str(text)
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z0-9\s.!?,\'-]', '', text)
        text = text.lower()
        text = ' '.join(text.split())
        
        return text.strip()


# ============================================
# STATE MANAGEMENT
# ============================================

class PipelineState:
    
    def __init__(self, state_file: str):
        self.state_file = state_file
        self.state = self._load()
    
    def _load(self) -> Dict:
        if Path(self.state_file).exists():
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {
            'last_run': None,
            'last_review_date': None,
            'total_reviews_collected': 0,
            'total_reviews_processed': 0,
            'runs': []
        }
    
    def save(self):
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)
    
    def update(self, collected: int, processed: int, latest_date: Optional[datetime]):
        run_info = {
            'timestamp': datetime.now().isoformat(),
            'reviews_collected': collected,
            'reviews_processed': processed,
            'latest_review_date': latest_date.isoformat() if latest_date else None
        }
        
        self.state['last_run'] = run_info['timestamp']
        self.state['last_review_date'] = run_info['latest_review_date']
        self.state['total_reviews_collected'] += collected
        self.state['total_reviews_processed'] += processed
        self.state['runs'].append(run_info)
        
        if len(self.state['runs']) > 50:
            self.state['runs'] = self.state['runs'][-50:]
        
        self.save()


# ============================================
# PRODUCTION PIPELINE
# ============================================

class ProductionPipeline:
    
    def __init__(self, config: ProductionConfig):
        self.config = config
        self.state = PipelineState(config.STATE_FILE)
        self.cleaner = TextCleaner()
        self.quality_checker = EnhancedQualityChecker()
        self._setup_logging()
        self._initialize_databases()
    
    def _setup_logging(self):
        logging.basicConfig(
            level=self.config.LOG_LEVEL,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.LOG_FILE),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _initialize_databases(self):
        # Raw database
        conn_raw = sqlite3.connect(self.config.RAW_DB)
        cursor = conn_raw.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reviews_raw (
                review_id TEXT PRIMARY KEY,
                app_id TEXT NOT NULL,
                user_name TEXT,
                content TEXT,
                score INTEGER NOT NULL,
                thumbs_up_count INTEGER,
                reviewed_at TIMESTAMP NOT NULL,
                app_version TEXT,
                reply_content TEXT,
                scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_raw_date ON reviews_raw(reviewed_at)")
        conn_raw.commit()
        conn_raw.close()
        
        # Production database
        conn_prod = sqlite3.connect(self.config.PRODUCTION_DB)
        cursor = conn_prod.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reviews_production (
                review_id TEXT PRIMARY KEY,
                app_id TEXT NOT NULL,
                user_name TEXT,
                content_original TEXT,
                content_cleaned TEXT,
                score INTEGER NOT NULL,
                sentiment_binary TEXT,
                sentiment_label INTEGER,
                thumbs_up_count INTEGER,
                reviewed_at TIMESTAMP NOT NULL,
                app_version TEXT,
                text_length INTEGER,
                word_count INTEGER,
                quality_status TEXT,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prod_date ON reviews_production(reviewed_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prod_sentiment ON reviews_production(sentiment_binary)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_prod_score ON reviews_production(score)")
        conn_prod.commit()
        conn_prod.close()
        
        self.logger.info("Databases initialized")
    
    def get_cutoff_date(self) -> Optional[datetime]:
        # Check production DB for latest review
        conn = sqlite3.connect(self.config.PRODUCTION_DB)
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(reviewed_at) FROM reviews_production")
        result = cursor.fetchone()[0]
        conn.close()
        
        if result:
            latest = datetime.fromisoformat(result)
            return latest - timedelta(hours=self.config.CHECK_BACK_HOURS)
        
        return None
    
    def scrape_new_reviews(self) -> Tuple[int, Optional[datetime]]:
        self.logger.info("="*70)
        self.logger.info("STEP 1: SCRAPING NEW REVIEWS")
        self.logger.info("="*70)
        
        cutoff_date = self.get_cutoff_date()
        if cutoff_date:
            self.logger.info(f"Collecting reviews newer than: {cutoff_date}")
        else:
            self.logger.info("First run - collecting all reviews")
        
        conn = sqlite3.connect(self.config.RAW_DB)
        cursor = conn.cursor()
        
        collected = 0
        latest_date = None
        continuation_token = None
        stop = False
        
        while collected < self.config.MAX_REVIEWS_PER_RUN and not stop:
            try:
                result, continuation_token = reviews(
                    self.config.APP_ID,
                    lang='en',
                    country='us',
                    sort=Sort.NEWEST,
                    count=self.config.BATCH_SIZE,
                    continuation_token=continuation_token
                )
                
                if not result:
                    break
                
                new_in_batch = 0
                for review in result:
                    review_date = review.get('at')
                    
                    if not latest_date or (review_date and review_date > latest_date):
                        latest_date = review_date
                    
                    if cutoff_date and review_date and review_date <= cutoff_date:
                        stop = True
                        break
                    
                    try:
                        cursor.execute("""
                            INSERT OR IGNORE INTO reviews_raw 
                            (review_id, app_id, user_name, content, score, 
                             thumbs_up_count, reviewed_at, app_version, reply_content)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            review['reviewId'], self.config.APP_ID,
                            review.get('userName'), review.get('content'),
                            review.get('score'), review.get('thumbsUpCount', 0),
                            review_date, review.get('appVersion'),
                            review.get('replyContent')
                        ))
                        
                        if cursor.rowcount > 0:
                            collected += 1
                            new_in_batch += 1
                    except sqlite3.Error as e:
                        self.logger.error(f"Error inserting: {e}")
                
                conn.commit()
                self.logger.info(f"Batch: {new_in_batch} new reviews")
                
                if not continuation_token or new_in_batch == 0:
                    break
                
                time.sleep(self.config.DELAY_BETWEEN_BATCHES)
                
            except Exception as e:
                self.logger.error(f"Scraping error: {e}")
                break
        
        conn.close()
        self.logger.info(f"Scraping complete: {collected} new reviews")
        
        return collected, latest_date
    
    def process_raw_reviews(self) -> int:
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 2: PROCESSING & FILTERING")
        self.logger.info("="*70)
        
        conn_raw = sqlite3.connect(self.config.RAW_DB)
        conn_prod = sqlite3.connect(self.config.PRODUCTION_DB)
        
        try:
            existing_ids = set(row[0] for row in conn_prod.execute(
                "SELECT review_id FROM reviews_production"
            ).fetchall())
        except sqlite3.OperationalError:
            existing_ids = set()
        
        all_raw = conn_raw.execute("""
            SELECT * FROM reviews_raw
            ORDER BY reviewed_at DESC
        """).fetchall()
        
        # Filter to only unprocessed
        unprocessed = [r for r in all_raw if r[0] not in existing_ids]
        
        self.logger.info(f"Found {len(unprocessed)} unprocessed reviews")
        
        processed_count = 0
        filtered_out = {'too_short': 0, 'spam_pattern': 0, 'non_english': 0, 
                       'abnormal_vowels': 0, 'excessive_repetition': 0, 
                       'low_word_validity': 0, 'passed': 0}
        
        cursor_prod = conn_prod.cursor()
        
        for review in unprocessed:
            review_id, app_id, user_name, content, score, thumbs_up, reviewed_at, app_version, reply_content, _ = review
            
            if not content:
                filtered_out['too_short'] += 1
                continue
            
            content_cleaned = self.cleaner.clean(content)
            
            is_quality, reason = self.quality_checker.is_acceptable_quality(
                content_cleaned, self.config
            )
            
            filtered_out[reason] += 1
            
            if not is_quality:
                continue
            
            text_length = len(content_cleaned)
            word_count = len(content_cleaned.split())
            
            if score >= 4:
                sentiment = 'positive'
                sentiment_label = 2
            elif score <= 2:
                sentiment = 'negative'
                sentiment_label = 0
            else:
                sentiment = 'neutral'
                sentiment_label = 1
            
            # Insert into production
            try:
                cursor_prod.execute("""
                    INSERT OR IGNORE INTO reviews_production
                    (review_id, app_id, user_name, content_original, content_cleaned,
                     score, sentiment_binary, sentiment_label, thumbs_up_count,
                     reviewed_at, app_version, text_length, word_count, quality_status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    review_id, app_id, user_name, content, content_cleaned,
                    score, sentiment, sentiment_label, thumbs_up,
                    reviewed_at, app_version, text_length, word_count, 'passed'
                ))
                
                if cursor_prod.rowcount > 0:
                    processed_count += 1
            except sqlite3.Error as e:
                self.logger.error(f"Error processing: {e}")
        
        conn_prod.commit()
        conn_raw.close()
        conn_prod.close()
        
        self.logger.info(f"Processing complete: {processed_count} reviews added to production")
        self.logger.info(f"Filtering summary:")
        for reason, count in filtered_out.items():
            if count > 0:
                self.logger.info(f"  {reason}: {count}")
        
        return processed_count
    
    def run(self):
        self.logger.info("\n" + "="*70)
        self.logger.info("PRODUCTION PIPELINE - START")
        self.logger.info(f"Timestamp: {datetime.now()}")
        self.logger.info("="*70)
        
        try:
            # Step 1: Scrape
            collected, latest_date = self.scrape_new_reviews()
            
            # Step 2: Process
            processed = self.process_raw_reviews()
            
            # Update state
            self.state.update(collected, processed, latest_date)
            
            # Summary
            self.logger.info("\n" + "="*70)
            self.logger.info("PIPELINE COMPLETE")
            self.logger.info("="*70)
            self.logger.info(f"New reviews collected: {collected}")
            self.logger.info(f"Reviews processed to production: {processed}")
            self.logger.info(f"Total lifetime reviews: {self.state.state['total_reviews_processed']}")
            
            return processed
            
        except Exception as e:
            self.logger.error(f"Pipeline error: {e}", exc_info=True)
            return 0


# ============================================
# AUTOMATION SETUP
# ============================================

def print_automation_instructions():
    """Print setup instructions for 12-hour automation"""
    print("\n" + "="*70)
    print("AUTOMATION SETUP - RUN EVERY 12 HOURS")
    print("="*70)
    
    print("\n=== WINDOWS (Task Scheduler) ===")
    print("1. Open Task Scheduler")
    print("2. Create Basic Task: 'Review Pipeline'")
    print("3. Trigger: Daily")
    print("4. Start time: 12:00 AM")
    print("5. Action: Start a program")
    print(f"   Program: {Path(sys.executable)}")
    print(f"   Arguments: \"{Path(__file__).absolute()}\"")
    print("6. After creating, edit task:")
    print("   - Go to 'Triggers' tab")
    print("   - Edit trigger")
    print("   - Check 'Repeat task every: 12 hours'")
    print("   - Duration: Indefinitely")
    
    print("\n=== LINUX/MAC (Cron) ===")
    print("Run: crontab -e")
    print("Add these lines:")
    print(f"0 */12 * * * cd {Path.cwd()} && {sys.executable} {Path(__file__).absolute()}")
    print("# This runs at 12 AM and 12 PM daily")
    
    print("\n=== VERIFY ===")
    print("Check logs after automation is set up:")
    print(f"  tail -f {ProductionConfig.LOG_FILE}")


# ============================================
# MAIN
# ============================================

def main():
    """Main execution"""
    
    config = ProductionConfig()
    pipeline = ProductionPipeline(config)
    
    processed = pipeline.run()
    
    # Show automation instructions
    if '--setup' in sys.argv:
        print_automation_instructions()
    
    return processed


if __name__ == "__main__":
    main()