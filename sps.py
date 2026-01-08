import cv2
import mediapipe as mp
import random
import time

# ---------------- CONFIG ----------------
ROUNDS = 5
GESTURES = ["STONE", "PAPER", "SCISSORS"]

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ---------------- GAME LOGIC ----------------
def get_winner(p1, p2):
    if p1 == p2:
        return 0
    if (p1 == "STONE" and p2 == "SCISSORS") or \
       (p1 == "PAPER" and p2 == "STONE") or \
       (p1 == "SCISSORS" and p2 == "PAPER"):
        return 1
    return 2

def detect_gesture(landmarks):
    fingers = []

    # Thumb
    fingers.append(landmarks[4].x < landmarks[3].x)

    # Other fingers
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(landmarks[tip].y < landmarks[pip].y)

    if sum(fingers) == 0:
        return "STONE"
    elif sum(fingers) == 5:
        return "PAPER"
    elif fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
        return "SCISSORS"
    return None

# ---------------- INITIAL SETUP ----------------
cap = cv2.VideoCapture(0)

print("\nSelect Mode:")
print("1. User vs Robot")
print("2. User vs User")
mode = input("Enter choice (1/2): ").strip()

if mode == "1":
    player1 = input("Enter your name: ")
    player2 = "Robot 🤖"
else:
    player1 = input("Enter Player 1 name: ")
    player2 = input("Enter Player 2 name: ")

score1, score2 = 0, 0
round_no = 1

time.sleep(1)

# ---------------- MAIN GAME LOOP ----------------
while round_no <= ROUNDS:
    p1_move, p2_move = None, None

    while p1_move is None or (mode == "2" and p2_move is None):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for idx, hand in enumerate(result.multi_hand_landmarks):
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hand.landmark)

                if gesture:
                    if idx == 0:
                        p1_move = gesture
                    elif idx == 1 and mode == "2":
                        p2_move = gesture

        cv2.putText(frame, f"Round {round_no}/{ROUNDS}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        if p1_move is None:
            cv2.putText(frame, f"{player1}: Show hand", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if mode == "2" and p2_move is None:
            cv2.putText(frame, f"{player2}: Show hand", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Stone Paper Scissors", frame)
        cv2.waitKey(1)

    # Robot chooses ONLY after user move
    if mode == "1":
        p2_move = random.choice(GESTURES)

    # Decide winner ONLY when both are valid
    winner = get_winner(p1_move, p2_move)
    if winner == 1:
        score1 += 1
    elif winner == 2:
        score2 += 1

    result_frame = frame.copy()
    cv2.putText(result_frame, f"{player1}: {p1_move}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(result_frame, f"{player2}: {p2_move}", (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(result_frame, f"Score {score1} : {score2}", (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Stone Paper Scissors", result_frame)
    cv2.waitKey(2000)

    round_no += 1

# ---------------- FINAL RESULT ----------------
final = frame.copy()
winner_text = player1 if score1 > score2 else player2 if score2 > score1 else "DRAW"
cv2.putText(final, f"Winner: {winner_text}", (100, 200),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

cv2.imshow("Stone Paper Scissors", final)
cv2.waitKey(4000)

cap.release()
cv2.destroyAllWindows()
