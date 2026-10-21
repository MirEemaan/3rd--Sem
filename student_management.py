students = []

while True:
    print("\n--- Student Management System ---")
    print("1. Add Student")
    print("2. View Students")
    print("3. Search Student")
    print("4. Delete Student")
    print("5. Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        name = input("Enter student name: ")
        roll = input("Enter roll number: ")
        students.append({"name": name, "roll": roll})
        print("Student added successfully!")

    elif choice == "2":
        if not students:
            print("No students found.")
        else:
            for student in students:
                print("Name:", student["name"], "| Roll:", student["roll"])

    elif choice == "3":
        roll = input("Enter roll number: ")
        found = False

        for student in students:
            if student["roll"] == roll:
                print("Name:", student["name"], "| Roll:", student["roll"])
                found = True
                break

        if not found:
            print("Student not found.")

    elif choice == "4":
        roll = input("Enter roll number to delete: ")

        for student in students:
            if student["roll"] == roll:
                students.remove(student)
                print("Student deleted!")
                break
        else:
            print("Student not found.")

    elif choice == "5":
        print("Goodbye!")
        break

    else:
        print("Invalid choice!")
