import requests
from bs4 import BeautifulSoup
import pandas as pd
import logging
import time
import argparse
import sys
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept-Language': 'en-us,en;q=0.5'
}

def get_product_name_from_url(url):
    match = re.search(r'/([^/]+)-product-reviews/', url)
    if match:
        return match.group(1).replace('-', ' ')
    return 'product_reviews'

def scrape_reviews(url, output_file=None, max_pages=44):
    if not output_file:
        product_name = get_product_name_from_url(url)
        output_file = f"{product_name} Reviews.csv"
    customer_names = []
    review_title = []
    ratings = []
    comments = []
    for i in range(1, max_pages + 1):
        page_url = f"{url}&page={i}"
        for attempt in range(3):
            try:
                logging.info(f"Fetching page {i}: {page_url} (Attempt {attempt+1})")
                page = requests.get(page_url, headers=headers, timeout=10)
                if page.status_code != 200:
                    logging.error(f"Failed to fetch page {i}, status code: {page.status_code}")
                    continue
                soup = BeautifulSoup(page.content, 'html.parser')
                review_blocks = soup.find_all('div', class_='col EPCmJX Ma1fCG')
                logging.info(f"Found {len(review_blocks)} review blocks on page {i}")
                for block in review_blocks:
                    rating = block.find('div', class_='XQDdHH Ga3i8K')
                    ratings.append(rating.get_text(strip=True) if rating else '')
                    title = block.find('p', class_='z9E0IG')
                    review_title.append(title.get_text(strip=True) if title else '')
                    comment = block.find('div', class_='ZmyHeo')
                    if comment:
                        comment_text = comment.get_text(separator=' ', strip=True)
                        comments.append(comment_text)
                    else:
                        comments.append('')
                    name = block.find('p', class_='_2NsDsF AwS1CA')
                    customer_names.append(name.get_text(strip=True) if name else '')
                time.sleep(1)
                break
            except Exception as e:
                logging.error(f"Exception on page {i}, attempt {attempt+1}: {e}")
                time.sleep(2)
                continue
    min_length = min(len(customer_names), len(review_title), len(ratings), len(comments))
    customer_names = customer_names[:min_length]
    review_title = review_title[:min_length]
    ratings = ratings[:min_length]
    comments = comments[:min_length]
    data = {
        'Customer Name': customer_names,
        'Review Title': review_title,
        'Rating': ratings,
        'Comment': comments
    }
    df = pd.DataFrame(data)
    df.drop_duplicates(subset=['Customer Name', 'Review Title', 'Comment'], inplace=True)
    logging.info(f"Scraped {len(df)} unique reviews.")
    df.to_csv(output_file, index=False)
    logging.info(f"Saved reviews to CSV file: {output_file}")
    print(f"\n✅ Scraping complete! Output: {output_file}\nNext: Run data_clean.py to preprocess the reviews.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flipkart Review Scraper")
    parser.add_argument('--url', type=str, required=True, help='Product review page URL')
    parser.add_argument('--output', type=str, default=None, help='Output CSV file (auto-named if not provided)')
    parser.add_argument('--max_pages', type=int, default=44, help='Number of pages to scrape')
    args = parser.parse_args()
    try:
        scrape_reviews(args.url, output_file=args.output, max_pages=args.max_pages)
    except Exception as e:
        logging.error(f"Scraping failed: {e}")
        sys.exit(1)