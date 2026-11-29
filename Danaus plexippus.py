
p = 1.22754 # air density (dry)
A = .003336 # @ m^2
m_male = .00056
m_female = .00053
c_L_input = input("Enter Lift coefficient: ")

v_input = input("Enter wind speed: ") # @ m/s


# 002861258591099976

try:

    c_l = float(c_L_input)
    v = float(v_input)
    force_lift_str = .5 * A * p * c_l * v**2
    print(force_lift_str)

except ValueError:

    print("Invalid input(s)")

