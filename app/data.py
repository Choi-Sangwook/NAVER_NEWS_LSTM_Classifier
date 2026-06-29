"""네이버 뉴스 기사 분류 실습용 데이터 수집 모듈."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import requests
from bs4 import BeautifulSoup


# 크롤링 결과를 캐싱할 CSV 파일 경로를 프로젝트 루트의 data 폴더 기준으로 정한다.
# data.py는 app/ 안에 있으므로 부모의 부모가 프로젝트 루트가 된다.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "naver_news.csv"

# 크롤링 기준이 되는 네이버 뉴스 섹션 페이지의 공통 URL이다. 뒤에 섹션 번호가 붙는다.
BASE_URL = "https://news.naver.com/section/"

# "기사 더보기"를 눌렀을 때 호출되는 네이버 내부 API로, 섹션별 기사 목록을 페이지 단위로 돌려준다.
ARTICLE_LIST_API = "https://news.naver.com/section/template/SECTION_ARTICLE_LIST"

# 섹션마다 더보기를 몇 번까지 따라가며 기사를 모을지 정한다. 페이지당 약 36건이 추가된다.
PAGES_PER_SECTION = 24

# 네이버 뉴스 섹션 번호와 그 섹션이 의미하는 카테고리명을 짝지어 둔다.
# URL 뒤에는 튜플의 0번(섹션 번호)이 붙고, 1번(카테고리명)은 해당 페이지의 라벨로 쓰인다.
SECTIONS: List[Tuple[int, str]] = [
    (100, "정치"),
    (101, "경제"),
    (102, "사회"),
    (103, "생활/문화"),
    (104, "세계"),
    (105, "IT/과학"),
]

# 일부 서버가 봇 요청을 막기 때문에 평범한 브라우저처럼 보이도록 User-Agent를 지정한다.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def fetch_news_titles(url: str, class_name: str = "sa_list") -> List[str]:
    """기준 URL 페이지에서 지정한 class 안의 strong 태그 텍스트를 모두 모아 반환한다."""

    response = requests.get(url, headers=HEADERS, timeout=10)        # 해당 URL로 GET 요청을 보낸다.
    response.raise_for_status()                                     # 응답 코드가 정상(2xx)이 아니면 예외를 발생시킨다.
    soup = BeautifulSoup(response.content, "html.parser")           # 한글 깨짐을 막기 위해 원본 바이트(content)를 파싱한다.

    titles: List[str] = []                                          # 추출한 뉴스 제목을 담을 리스트를 준비한다.
    for ul in soup.find_all("ul", class_=class_name):               # 주어진 class 이름을 가진 모든 ul 태그를 찾는다.
        for strong in ul.find_all("strong", class_="sa_text_strong"):  # ul 안의 모든 li에 들어 있는 제목 strong 태그를 찾는다.
            text = strong.get_text(strip=True)                      # strong 태그의 텍스트만 추출하고 앞뒤 공백을 제거한다.
            if text:                                                # 빈 문자열은 제외한다.
                titles.append(text)                                 # 정상적인 제목만 결과 리스트에 추가한다.
    return titles                                                   # 수집한 뉴스 제목 목록을 반환한다.


def fetch_section_titles(section_id: int, max_pages: int = PAGES_PER_SECTION) -> List[str]:
    """더보기 API의 커서를 따라가며 한 섹션에서 여러 페이지의 뉴스 제목을 모은다."""

    titles: List[str] = []                                          # 해당 섹션에서 모은 제목을 담을 리스트를 준비한다.
    cursor = ""                                                     # 첫 페이지는 커서 없이 요청한다.
    referer = {"Referer": f"{BASE_URL}{section_id}"}                # 내부 API는 Referer가 있어야 정상 응답한다.
    for _ in range(max_pages):                                      # 지정한 페이지 수만큼 더보기를 반복한다.
        params = {"sid": str(section_id), "next": cursor}           # 섹션 번호와 다음 페이지 커서를 파라미터로 넘긴다.
        response = requests.get(ARTICLE_LIST_API, headers={**HEADERS, **referer}, params=params, timeout=10)
        response.raise_for_status()                                 # 응답 코드가 정상이 아니면 예외를 발생시킨다.
        html = response.json().get("renderedComponent", {}).get("SECTION_ARTICLE_LIST", "")  # 응답 JSON에서 기사 목록 HTML을 꺼낸다.
        if not html:                                                # 더 이상 내려줄 기사가 없으면
            break                                                   # 반복을 멈춘다.
        soup = BeautifulSoup(html, "html.parser")                   # 기사 목록 HTML을 파싱한다.
        for strong in soup.select("strong.sa_text_strong"):         # 모든 제목 strong 태그를 찾는다.
            text = strong.get_text(strip=True)                      # 제목 텍스트만 추출한다.
            if text:                                                # 빈 문자열은 제외한다.
                titles.append(text)                                 # 제목을 결과에 추가한다.
        cursor_nodes = soup.select("[data-cursor]")                 # 다음 페이지 커서를 가진 노드들을 찾는다.
        if not cursor_nodes:                                        # 커서가 없으면 마지막 페이지이므로
            break                                                   # 반복을 멈춘다.
        cursor = cursor_nodes[-1]["data-cursor"]                    # 마지막 기사의 커서를 다음 요청에 사용한다.
    return titles                                                   # 섹션에서 모은 제목 목록을 반환한다.


def collect_news_data() -> List[Tuple[str, str]]:
    """모든 섹션을 순회하며 (뉴스 제목, 카테고리) 튜플 목록을 수집해 반환한다."""

    data: List[Tuple[str, str]] = []                                # SAMPLE_DATA와 같은 형태로 저장할 리스트를 준비한다.
    seen: set[str] = set()                                          # 중복 제목을 걸러내기 위한 집합을 준비한다.
    for section_id, category in SECTIONS:                           # 섹션 번호와 카테고리명을 함께 순회한다.
        for title in fetch_section_titles(section_id):              # 더보기 API로 섹션의 여러 페이지 제목을 모은다.
            if title in seen:                                       # 다른 곳에서 이미 본 제목이면
                continue                                            # 라벨 충돌을 막기 위해 건너뛴다.
            seen.add(title)                                         # 처음 본 제목으로 기록한다.
            data.append((title, category))                          # (제목, 카테고리) 튜플로 묶어 결과에 추가한다.
    return data                                                     # 전체 섹션에서 모은 데이터를 반환한다.


def save_news_to_csv(data: List[Tuple[str, str]], path: Path = CSV_PATH) -> None:
    """수집한 (제목, 카테고리) 목록을 CSV 파일로 저장한다."""

    path.parent.mkdir(parents=True, exist_ok=True)                  # data 폴더가 없으면 만든다.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:    # 엑셀에서도 한글이 깨지지 않도록 utf-8-sig로 연다.
        writer = csv.writer(f)                                      # CSV 작성기를 만든다.
        writer.writerow(["text", "category"])                       # 헤더 행을 먼저 쓴다.
        writer.writerows(data)                                      # 모든 (제목, 카테고리) 행을 한 번에 쓴다.


def load_news_from_csv(path: Path = CSV_PATH) -> List[Tuple[str, str]]:
    """CSV 파일에서 (제목, 카테고리) 목록을 읽어 반환한다."""

    data: List[Tuple[str, str]] = []                                # 읽어 온 행을 담을 리스트를 준비한다.
    with open(path, "r", encoding="utf-8-sig", newline="") as f:    # 저장 때와 동일한 인코딩으로 연다.
        reader = csv.reader(f)                                      # CSV 읽기 객체를 만든다.
        next(reader, None)                                          # 헤더 행은 건너뛴다.
        for row in reader:                                          # 나머지 행을 순회한다.
            if len(row) == 2:                                       # 제목과 카테고리가 모두 있는 행만 사용한다.
                data.append((row[0], row[1]))                       # 튜플로 묶어 결과에 추가한다.
    return data                                                     # 읽어 온 데이터를 반환한다.


def get_sample_data(path: Path = CSV_PATH) -> List[Tuple[str, str]]:
    """CSV 캐시가 있으면 읽어 오고, 없으면 크롤링 후 CSV로 저장한 뒤 반환한다."""

    if path.exists():                                               # CSV 파일이 이미 있는지 확인한다.
        return load_news_from_csv(path)                             # 있으면 크롤링 없이 파일에서 읽어 온다.
    data = collect_news_data()                                      # 없으면 네이버 뉴스를 새로 크롤링한다.
    save_news_to_csv(data, path)                                    # 다음 실행을 위해 결과를 CSV로 저장한다.
    return data                                                     # 수집한 데이터를 반환한다.


# CSV 캐시가 있으면 그대로 쓰고, 없으면 크롤링해서 CSV를 만든 뒤 SAMPLE_DATA에 채운다.
SAMPLE_DATA: List[Tuple[str, str]] = get_sample_data()


def load_sample_data() -> Tuple[List[str], List[str]]:
    """수집한 데이터를 기사 제목 목록과 라벨 목록으로 분리해서 반환한다."""

    texts = [text for text, _ in SAMPLE_DATA]    # 각 튜플의 첫 번째 값인 기사 제목만 모은다.
    labels = [label for _, label in SAMPLE_DATA] # 각 튜플의 두 번째 값인 카테고리 라벨만 모은다.
    return texts, labels                         # 모델 학습에 사용할 입력 데이터와 정답 데이터를 반환한다.
