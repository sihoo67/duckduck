# Hyperspace Starfield
import curses, math, random, time

class Star:
    __slots__ = ("x","y","z","pz")
    def __init__(self, w, h, depth):
        self.reset(w, h, depth)

    def reset(self, w, h, depth):
        # x,y: -1..1 공간에서 무작위 배치
        angle = random.random() * 2*math.pi
        r = (random.random()**0.5)  # 중심 과밀 방지
        self.x = math.cos(angle) * r
        self.y = math.sin(angle) * r * (h / w if w else 1)
        self.z = random.uniform(0.15, 1.0) * depth
        self.pz = self.z

def clamp(v,a,b): return a if v<a else b if v>b else v

def main(stdscr):
    curses.curs_set(0)
    curses.use_default_colors()
    stdscr.nodelay(True)
    stdscr.timeout(0)

    # 색상 세팅(가능한 터미널만)
    colors = []
    if curses.has_colors():
        curses.start_color()
        base = [curses.COLOR_WHITE, curses.COLOR_CYAN, curses.COLOR_BLUE, curses.COLOR_MAGENTA, curses.COLOR_YELLOW]
        for i, c in enumerate(base, start=1):
            curses.init_pair(i, c, -1)
            colors.append(curses.color_pair(i))
    else:
        colors = [0]

    t0 = time.perf_counter()
    warp = 0.75     # 기본 속도
    hyper = False   # 하이퍼스페이스 토글
    glow = True     # 꼬리 밝기 효과
    fps_smooth = 60.0

    stars = []
    last_size = (0,0)
    depth = 1.0

    def ensure_stars():
        nonlocal stars, last_size, depth
        h, w = stdscr.getmaxyx()
        if w <= 2 or h <= 3:
            return
        if (w,h) != last_size or not stars:
            last_size = (w,h)
            area = w*h
            n = clamp(int(area/20), 80, 2000)  # 화면에 비례
            stars = [Star(w,h,depth) for _ in range(n)]

    while True:
        now = time.perf_counter()
        dt = clamp(now - t0, 1/240, 1/20)  # 프레임 시간 안정화
        t0 = now
        ensure_stars()
        h, w = stdscr.getmaxyx()
        if w <= 2 or h <= 3:
            stdscr.erase()
            stdscr.addstr(0,0,"▣ 창을 좀 더 키워주세요.")
            stdscr.refresh()
            time.sleep(0.05)
            continue

        cx, cy = w//2, h//2
        fov = min(w, h) * 0.9

        # 입력
        try:
            key = stdscr.getch()
        except:
            key = -1

        if key != -1:
            if key in (ord('q'), ord('Q')):
                break
            elif key in (curses.KEY_UP, ord('w'), ord('W')):
                warp = clamp(warp + 0.10, 0.05, 8.0)
            elif key in (curses.KEY_DOWN, ord('s'), ord('S')):
                warp = clamp(warp - 0.10, 0.05, 8.0)
            elif key in (ord(' '),):
                hyper = not hyper
            elif key in (ord('g'), ord('G')):
                glow = not glow

        speed = warp * (6.0 if hyper else 1.0)

        stdscr.erase()

        # 배경 그라데이션 느낌(미세한 노이즈)
        # 성능 고려: 아주 가볍게
        if h*w < 12000:
            for _ in range(80):
                ry = random.randrange(h)
                rx = random.randrange(w)
                try:
                    stdscr.addstr(ry, rx, "·", 0)
                except curses.error:
                    pass

        # 별 업데이트 & 렌더
        max_len = 8 if hyper else 3
        for s in stars:
            s.pz = s.z
            s.z -= dt * speed * 0.6
            if s.z <= 0.02:
                s.reset(w,h,depth)

            # 3D -> 2D 투영
            sx = int(cx + (s.x / s.z) * fov)
            sy = int(cy + (s.y / s.z) * fov)

            psx = int(cx + (s.x / s.pz) * fov)
            psy = int(cy + (s.y / s.pz) * fov)

            # 화면 밖이면 리셋
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                if random.random() < 0.1:
                    s.reset(w,h,depth)
                continue

            # 깊이에 따른 문자/밝기
            znorm = clamp((1.2 - s.z) / 1.2, 0.0, 1.0)
            idx = int(znorm * (len(colors)-1)) if colors else 0
            attr = colors[idx] | (curses.A_BOLD if znorm > 0.7 else 0)

            char = "·"
            if znorm > 0.85: char = "✦"
            elif znorm > 0.6: char = "*"
            elif znorm > 0.35: char = "+"

            # 꼬리(모션블러) 그리기
            if glow:
                dx = sx - psx
                dy = sy - psy
                steps = max(1, min(max_len, int(math.hypot(dx,dy))))
                for i in range(steps):
                    x = psx + dx * i // steps
                    y = psy + dy * i // steps
                    fade = max(0, steps - i - 1)
                    a = attr
                    if fade > 0:
                        a = a | curses.A_DIM
                    try:
                        stdscr.addstr(y, x, "·", a)
                    except curses.error:
                        pass

            # 별 본체
            try:
                stdscr.addstr(sy, sx, char, attr)
            except curses.error:
                pass

        # HUD
        hud = f"[Q] 종료  [↑/↓] 속도 {warp:0.2f}x  [Space] 하이퍼스페이스 {'ON' if hyper else 'OFF'}  [G] 꼬리 {'ON' if glow else 'OFF'}"
        info = "Hyperspace Starfield — 우주로 간다!"
        try:
            stdscr.addstr(0, max(0, (w-len(info))//2), info, curses.A_BOLD | (colors[1] if len(colors)>1 else 0))
            stdscr.addstr(h-1, 1, hud[:w-2], curses.A_DIM)
        except curses.error:
            pass

        stdscr.refresh()

        # FPS 스무딩(가볍게)
        fps_smooth = fps_smooth * 0.9 + (1.0/dt) * 0.1
        time.sleep(0.001)

if __name__ == "__main__":
    curses.wrapper(main)