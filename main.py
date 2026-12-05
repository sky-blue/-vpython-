from vpython import *
import math
import time


# ============================================================
# 1. 기본 설정
# ============================================================

MU = 3.0035e-6

# 화면상 태양-지구 거리
R = 8.5

# 지구가 한 바퀴 공전하는 시간
PERIOD = 10.0
OMEGA = 2 * math.pi / PERIOD

# 우주선이 라그랑주점 근처에 생성되었을 때 자동 보정하는 범위
SNAP_RADIUS = 0.1

# RK4 적분 최대 시간 간격
MAX_INTEGRATION_STEP = 0.005

# 라그랑주점 마커의 z축 표시 위치
POINT_MARKER_Z = 0.38


# ============================================================
# 2. 화면 설정
# ============================================================

scene = canvas(
    title="태양-지구 라그랑주점 시뮬레이터",
    width=1100,
    height=700,
    background=vector(0.025, 0.035, 0.08),
    center=vector(0, 0, 0),
    range=10.5
)

scene.autoscale = False



# ============================================================
# 3. 좌표 회전 함수
# ============================================================

# z축을 기준으로 XY 평면에서 회전
def rotate2d(v, angle):

    c = math.cos(angle)
    s = math.sin(angle)

    return vector(
        v.x * c - v.y * s,
        v.x * s + v.y * c,
        v.z
    )


# 관성좌표계 -> 회전좌표계
def to_rotating(r, t):
    return rotate2d(r, -t)


# 회전좌표계 -> 관성좌표계
def to_inertial(r, t):
    return rotate2d(r, t)


# ============================================================
# 4. 라그랑주점 계산
# ============================================================

# 일차원 라그랑주점 방정식
def lagrange_function(x):

    r1 = abs(x + MU)
    r2 = abs(x - (1 - MU))

    return (
        x
        - (1 - MU) * (x + MU) / r1**3
        - MU * (x - (1 - MU)) / r2**3
    )


# 이분법으로 방정식의 근 계산
def bisect_root(func, a, b, iterations=100):

    fa = func(a)
    fb = func(b)

    if fa * fb > 0:
        raise ValueError("근의 범위를 찾을 수 없습니다.")

    for _ in range(iterations):

        mid = (a + b) / 2
        fm = func(mid)

        if fa * fm <= 0:
            b = mid
            fb = fm
        else:
            a = mid
            fa = fm

    return (a + b) / 2


def calculate_lagrange_points():

    eps = 1e-7

    # L1: 태양과 지구 사이
    x1 = bisect_root(
        lagrange_function,
        -MU + eps,
        1 - MU - eps
    )

    # L2: 지구 바깥쪽
    x2 = bisect_root(
        lagrange_function,
        1 - MU + eps,
        2.0
    )

    # L3: 태양 반대편
    x3 = bisect_root(
        lagrange_function,
        -2.0,
        -MU - eps
    )

    # L4, L5: 정삼각형 꼭짓점
    x4 = 0.5 - MU
    y4 = math.sqrt(3) / 2

    x5 = 0.5 - MU
    y5 = -math.sqrt(3) / 2

    return {
        "L1": vector(x1, 0, 0),
        "L2": vector(x2, 0, 0),
        "L3": vector(x3, 0, 0),
        "L4": vector(x4, y4, 0),
        "L5": vector(x5, y5, 0)
    }


lagrange_points = calculate_lagrange_points()


# ============================================================
# 5. 태양과 지구 생성
# ============================================================

sun = sphere(
    pos=vector(-MU, 0, 0) * R,
    radius=0.43,
    color=color.orange,
    emissive=True
)

earth = sphere(
    pos=vector(1 - MU, 0, 0) * R,
    radius=0.20,
    color=vector(0.2, 0.5, 1),
    emissive=True
)

sun_label = label(
    pos=sun.pos + vector(0, 0.55, 0),
    text="SUN",
    height=13,
    box=False,
    line=False,
    color=color.orange
)

earth_label = label(
    pos=earth.pos + vector(0, 0.35, 0),
    text="EARTH",
    height=12,
    box=False,
    line=False,
    color=color.cyan
)


# ============================================================
# 6. 라그랑주점 마커 생성
# ============================================================

lagrange_markers = {}
lagrange_labels = {}

point_colors = {
    "L1": color.green,
    "L2": color.green,
    "L3": color.green,
    "L4": color.green,
    "L5": color.green
}


for name, p in lagrange_points.items():

    # 실제 좌표는 회전좌표계에 저장
    initial_pos = (
        rotate2d(p, 0) * R
        + vector(0, 0, POINT_MARKER_Z)
    )

    marker = sphere(
        pos=initial_pos,
        radius=0.065,
        color=point_colors[name],
        emissive=True
    )

    point_label = label(
        pos=initial_pos + vector(0.08, 0.15, 0),
        text=name,
        height=12,
        box=False,
        line=False,
        color=point_colors[name]
    )

    lagrange_markers[name] = marker
    lagrange_labels[name] = point_label


# ============================================================
# 7. 중력 가속도 계산
# ============================================================

# 무차원 관성좌표계에서 계산
def acceleration(r, t):

    # 시간 t에서 태양과 지구의 위치
    sun_pos = rotate2d(
        vector(-MU, 0, 0),
        t
    )

    earth_pos = rotate2d(
        vector(1 - MU, 0, 0),
        t
    )

    # 우주선과 천체 사이의 거리 벡터
    ds = r - sun_pos
    de = r - earth_pos

    rs = max(mag(ds), 1e-8)
    re = max(mag(de), 1e-8)

    # 태양의 중력 가속도
    a_sun = -(1 - MU) * ds / rs**3

    # 지구의 중력 가속도
    a_earth = -MU * de / re**3

    return a_sun + a_earth


# ============================================================
# 8. RK4 적분
# ============================================================

def rk4_step(r, v, t, dt):

    # 1단계
    k1_r = v
    k1_v = acceleration(r, t)

    # 2단계
    k2_r = v + k1_v * (dt / 2)
    k2_v = acceleration(
        r + k1_r * (dt / 2),
        t + dt / 2
    )

    # 3단계
    k3_r = v + k2_v * (dt / 2)
    k3_v = acceleration(
        r + k2_r * (dt / 2),
        t + dt / 2
    )

    # 4단계
    k4_r = v + k3_v * dt
    k4_v = acceleration(
        r + k3_r * dt,
        t + dt
    )

    # 위치와 속도 업데이트
    new_r = r + (
        k1_r
        + 2 * k2_r
        + 2 * k3_r
        + k4_r
    ) * (dt / 6)

    new_v = v + (
        k1_v
        + 2 * k2_v
        + 2 * k3_v
        + k4_v
    ) * (dt / 6)

    return new_r, new_v


# ============================================================
# 9. 시뮬레이션 변수
# ============================================================

sim_time = 0.0

current_speed = 1.0
previous_speed = 1.0

ship_count = 0

ships = []

selected_ship = None

ship_colors = [
    color.cyan,
    color.magenta,
    color.orange,
    color.green,
    color.white,
    color.red,
    color.yellow
]


# ============================================================
# 10. 우주선 목록 UI
# ============================================================

def update_ship_count():

    ship_count_text.text = (
        f"현재 우주선: {len(ships)}대"
    )


def add_ship_ui(ship):

    scene.append_to_caption("\n")

    ship["ui_text"] = wtext(
        text=ship["name"] + " "
    )

    ship["ui_button"] = button(
        text="삭제",
        color=color.red,
        bind=lambda evt, s=ship: delete_ship(s)
    )

    scene.append_to_caption("\n")


# ============================================================
# 11. 우주선 추가
# ============================================================

def add_ship(world_pos=None, exact_point=None):

    global ship_count

    # 라그랑주점 버튼을 눌렀을 때
    if exact_point is not None:

        p = lagrange_points[exact_point]

        # .copy() 대신 새로운 vector 생성
        rotating_pos = vector(
            p.x,
            p.y,
            0
        )

    else:

        if world_pos is None:
            return

        # 클릭 위치를 회전좌표계로 변환
        rotating_pos = to_rotating(
            world_pos / R,
            sim_time
        )

        # XY 평면에 제한
        rotating_pos = vector(
            rotating_pos.x,
            rotating_pos.y,
            0
        )

        # 가까운 라그랑주점 검색
        nearest_name = None
        nearest_dist = float("inf")

        for name, p in lagrange_points.items():

            d = mag(rotating_pos - p)

            if d < nearest_dist:
                nearest_dist = d
                nearest_name = name

        # 라그랑주점 주변이면 정확한 위치로 이동
        if nearest_dist < SNAP_RADIUS:

            p = lagrange_points[nearest_name]

            rotating_pos = vector(
                p.x,
                p.y,
                0
            )

            print("라그랑주점 자동 보정:", nearest_name)

    # 회전좌표계 위치 -> 관성좌표계 위치
    r = to_inertial(
        rotating_pos,
        sim_time
    )

    r = vector(r.x, r.y, 0)

    # 회전좌표계에서 정지한 상태로 배치하기 위한 초기 속도
    v = vector(
        -r.y,
        r.x,
        0
    )

    # 우주선 추가 시점의 태양과 지구 위치
    initial_sun_pos = rotate2d(
        vector(-MU, 0, 0), sim_time
    )

    initial_earth_pos = rotate2d(
        vector(1 - MU, 0, 0), sim_time
    )

    # 초기 태양 및 지구 거리 (AU)
    initial_sun_distance = mag(r - initial_sun_pos)
    initial_earth_distance = mag(r - initial_earth_pos)

    # 우주선 번호
    ship_count += 1

    ship_name = "SHIP " + str(ship_count)

    ship_color = ship_colors[
        (ship_count - 1) % len(ship_colors)
    ]

    # ========================================================
    # make_trail 적용
    # ========================================================

    body = sphere(
        pos=r * R,
        radius=0.09,
        color=ship_color,
        emissive=True,

        # 자동 궤적 표시
        make_trail=True,

        # 연속적인 곡선
        trail_type="curve",

        # 궤적 굵기
        trail_radius=0.012,

        # 위치가 바뀔 때마다 기록
        interval=1,

        # 최대 궤적 점 개수
        retain=4000
    )

    ship_label = label(
        pos=body.pos + vector(0, 0.2, 0),
        text=ship_name,
        height=11,
        box=False,
        line=False,
        color=ship_color
    )

    ship = {
        "name": ship_name,

        "r": r,
        "v": v,

        "body": body,
        "label": ship_label,

        "initial_sun_distance": initial_sun_distance,
        "initial_earth_distance": initial_earth_distance
    }

    ships.append(ship)

    # UI에 우주선 추가
    add_ship_ui(ship)

    update_ship_count()

    print(
        ship_name,
        "배치 완료 / 초기 z 좌표:",
        r.z
    )


# ============================================================
# 12. 우주선 선택
# ============================================================

def select_ship(ship):

    global selected_ship

    if selected_ship is ship:

        selected_ship = None

    else:

        selected_ship = ship

    # 선택된 우주선 이름 표시
    for s in ships:

        if s is selected_ship:
            s["label"].text = s["name"] + " [선택]"
        else:
            s["label"].text = s["name"]


# ============================================================
# 13. 우주선 삭제
# ============================================================

def delete_ship(ship):

    global selected_ship

    if ship not in ships:
        return

    # 궤적 기록 중단
    ship["body"].make_trail = False

    # 기존 궤적 제거
    ship["body"].clear_trail()

    # 화면에서 객체 제거
    ship["body"].visible = False
    ship["label"].visible = False

    # UI에서 삭제
    ship["ui_text"].delete()
    ship["ui_button"].delete()

    # 목록에서 제거
    ships.remove(ship)

    if selected_ship is ship:
        selected_ship = None

    update_ship_count()

    print(ship["name"], "삭제 완료")


# ============================================================
# 14. 마우스 클릭 처리
# ============================================================

def on_mouse_click(evt):

    picked = scene.mouse.pick

    # 우주선을 클릭했는지 확인
    for ship in ships:

        if picked is ship["body"]:

            select_ship(ship)
            return

    # 라그랑주점 마커를 클릭했는지 확인
    for name, marker in lagrange_markers.items():

        if picked is marker:

            add_ship(exact_point=name)
            return

    # 다른 천체를 클릭했다면 무시
    if picked is not None:
        return

    # 빈 공간 클릭 시 XY 평면에 투영
    world_pos = scene.mouse.project(
        normal=vector(0, 0, 1),
        point=vector(0, 0, 0)
    )

    if world_pos is None:
        return

    add_ship(world_pos=world_pos)


scene.bind("click", on_mouse_click)


# ============================================================
# 15. 배속 슬라이더
# ============================================================

def on_speed_change(s):

    global current_speed
    global previous_speed

    current_speed = s.value

    if current_speed > 0:
        previous_speed = current_speed

    speed_text.text = (
        f" {current_speed:.1f}배"
    )


scene.append_to_caption("\n\n공전 배속: ")

speed_slider = slider(
    min=0,
    max=10,
    value=1,
    step=0.1,
    length=280,
    bind=on_speed_change
)

speed_text = wtext(
    text=" 1.0배"
)

scene.append_to_caption("\n\n")


# ============================================================
# 16. 라그랑주점 버튼
# ============================================================

scene.append_to_caption("라그랑주점에 우주선 배치: ")

for name in ["L1", "L2", "L3", "L4", "L5"]:

    button(
        text=name,
        bind=lambda evt, n=name: add_ship(exact_point=n)
    )

    scene.append_to_caption("  ")


# ============================================================
# 17. 우주선 목록
# ============================================================

scene.append_to_caption("\n\n")

ship_count_text = wtext(
    text="현재 우주선: 0대"
)

scene.append_to_caption(
    "\n\n===== 우주선 목록 =====\n"
)


# ============================================================
# 18. 스페이스바 일시정지
# ============================================================

def on_keydown(evt):

    global current_speed
    global previous_speed

    key = evt.key

    if key == " " or key.lower() in ("space", "spacebar"):

        if current_speed > 0:

            previous_speed = current_speed
            current_speed = 0

        else:

            current_speed = previous_speed

            if current_speed <= 0:
                current_speed = 1

            previous_speed = current_speed

        speed_slider.value = current_speed

        speed_text.text = (
            f" {current_speed:.1f}배"
        )


scene.bind("keydown", on_keydown)


# ============================================================
# 19. 천체와 라그랑주점 위치 업데이트
# ============================================================

def update_visual_positions():

    # 태양 위치
    sun_pos = rotate2d(
        vector(-MU, 0, 0),
        sim_time
    ) * R

    # 지구 위치
    earth_pos = rotate2d(
        vector(1 - MU, 0, 0),
        sim_time
    ) * R

    sun.pos = sun_pos
    earth.pos = earth_pos

    sun_label.pos = sun.pos + vector(0, 0.55, 0)
    earth_label.pos = earth.pos + vector(0, 0.35, 0)

    # 라그랑주점 위치
    for name, p in lagrange_points.items():

        rotated_pos = rotate2d(
            p,
            sim_time
        ) * R

        marker_pos = (
            rotated_pos
            + vector(0, 0, POINT_MARKER_Z)
        )

        lagrange_markers[name].pos = marker_pos

        lagrange_labels[name].pos = (
            marker_pos + vector(0.08, 0.15, 0)
        )


# ============================================================
# 20. 메인 시뮬레이션
# ============================================================

last_time = time.perf_counter()
last_report_time = time.perf_counter()

while True:

    rate(60)

    # 실제 경과 시간
    now = time.perf_counter()

    real_dt = now - last_time
    last_time = now

    # 갑작스러운 지연 방지
    real_dt = min(real_dt, 0.05)

    # 배속에 따른 무차원 시간 간격
    total_dt = OMEGA * real_dt * current_speed

    # 물리 계산
    if total_dt > 0:

        steps = max(
            1,
            math.ceil(total_dt / MAX_INTEGRATION_STEP)
        )

        dt = total_dt / steps

        for _ in range(steps):

            current_t = sim_time

            for ship in ships:

                new_r, new_v = rk4_step(
                    ship["r"],
                    ship["v"],
                    current_t,
                    dt
                )

                ship["r"] = vector(
                    new_r.x,
                    new_r.y,
                    0
                )

                ship["v"] = vector(
                    new_v.x,
                    new_v.y,
                    0
                )

            sim_time += dt

    # ========================================================
    # 화면 위치 업데이트
    # ========================================================

    update_visual_positions()

    for ship in ships:

        world_pos = ship["r"] * R

        ship["body"].pos = world_pos

        ship["label"].pos = (
            world_pos + vector(0, 0.2, 0)
        )

    # ========================================================
    # 우주선 거리 정보 출력 (1초마다)
    # ========================================================

    now_report = time.perf_counter()

    if now_report - last_report_time >= 1.0:

        last_report_time = now_report

        for ship in ships:

            # 현재 태양과 지구 위치
            sun_pos_now = rotate2d(
                vector(-MU, 0, 0), sim_time
            )

            earth_pos_now = rotate2d(
                vector(1 - MU, 0, 0), sim_time
            )

            # 현재 거리
            sun_distance = mag(
                ship["r"] - sun_pos_now
            )

            earth_distance = mag(
                ship["r"] - earth_pos_now
            )

            # 초기 거리와 비교한 오차
            sun_error = (
                sun_distance - ship["initial_sun_distance"]
            )

            earth_error = (
                earth_distance - ship["initial_earth_distance"]
            )

            # 회전좌표계로 변환
            rotating_pos = to_rotating(
                ship["r"], sim_time
            )

            # 가장 가까운 라그랑주점 탐색
            nearest_name = None
            nearest_distance = float("inf")

            for name, p in lagrange_points.items():

                d = mag(rotating_pos - p)

                if d < nearest_distance:
                    nearest_distance = d
                    nearest_name = name

            # 출력
            print(
                f"\n[{ship['name']}]\n"
                f"태양 거리 오차: {sun_error * R:+.6f} AU\n"
                f"지구 거리 오차: {earth_error * R:+.6f} AU\n"
                f"가까운 라그랑주점과의 거리: "
                f"{nearest_name}, {nearest_distance * R:.6f} AU"
            )

    # ========================================================
    # 화면 위치 업데이트
    # ========================================================

    update_visual_positions()

    for ship in ships:

        # 물리 계산 위치를 화면 좌표로 변환
        world_pos = ship["r"] * R

        ship["body"].pos = world_pos

        ship["label"].pos = (
            world_pos + vector(0, 0.2, 0)
        )