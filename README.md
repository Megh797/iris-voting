# 🗳️ Iris + Face Biometric Voting System

A **Flask-based biometric voting system** that uses a **laptop webcam** to capture iris + face images for voter verification and voting.  
This project integrates **Flask + MySQL + OpenCV (JS webcam capture)** for a secure and modern voting workflow.

---

## 🚀 Features
- 📷 **Iris + Face Capture** via browser webcam (using JavaScript).
- 👤 **Voter Registration** with biometric storage.
- 🔐 **Voter Verification** (iris + face scan).
- 🗳️ **Vote Casting** after successful verification.
- 📊 **Real-time Results Dashboard** with vote counts.
- 🛡️ Prevents duplicate voting (extendable with session/DB logic).

---

## 🛠️ Tech Stack
- **Backend:** Flask (Python)
- **Frontend:** Bootstrap 5 + JavaScript (Webcam API)
- **Database:** MySQL (XAMPP / MariaDB)
- **Libraries:** 
  - `opencv-python`
  - `mysql-connector-python`
  - `flask`

---


## 📂 Folder Structure
iris-voting-system/
│── app.py
│── iris_scanner.py
│── /templates
│    ├── index.html
│    ├── register.html
│    ├── verify.html
│    ├── vote.html
│    ├── admin.html
│── /static
│    ├── /uploads
│    ├── style.css


---

## 🗄️ Database Setup

Run the following SQL in **MySQL**:

```sql

## CREATE DATABASE iris_voting;

USE iris_voting;

-- Voters Table
CREATE TABLE voters (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    iris_image VARCHAR(255),
    face_image VARCHAR(255)
);

-- Candidates Table
CREATE TABLE candidates (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    party VARCHAR(100)
);

-- Votes Table
CREATE TABLE votes (
    id INT AUTO_INCREMENT PRIMARY KEY,
    voter_id INT,
    candidate_id INT,
    FOREIGN KEY (voter_id) REFERENCES voters(id),
    FOREIGN KEY (candidate_id) REFERENCES candidates(id)
);
## ⚙️ Installation

1. **Clone repo**
   ```bash
   git clone https://github.com/yourusername/iris-voting-system.git
   cd iris-voting-system


2. **Create virtual environment**

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows


3. **Install dependencies**

pip install flask opencv-python mysql-connector-python


4. **Update DB config in app.py**

def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="iris_voting"
    )

5. Run app

python app.py



---
