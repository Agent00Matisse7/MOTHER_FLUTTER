import pyfiglet

def print_blues_clues(text):
    colors = [45, 39, 33, 27, 21]
    total_colors = len(colors)
    text_length = len(text)
    BOLD = '\033[2m'
    RESET = '\033[0m'
    for i, char in enumerate(text):
        if char != " ":
            color_index = int((i / text_length) * total_colors)
            color_code = colors[color_index]
            print(f"{BOLD}\033[38;5;{color_code}m{char}", end="")
        else:
            print(" ", end="")

    print(RESET)


class Conversions:

    def conversion_velocity(self):
        userinput = input("Enter unit(mph) to be converted to velocity meters per second (m/s): ")
        try:
            x = float(userinput)
            if x <= 0:
                raise ValueError("Unit entered cannot be equal to 0, please try again")
            else:
                v = x * (1609.344  / 1 ) / (3600  / 1 )
                '''
                FULL FORMULA:
                mph × (1609.344 meters / 1 mile) / (3600 seconds / 1 hour)
                OR
                mph(x) * 0.44704
                '''
                print(f"Velocity meters per second (m/s): {v}")
                return v
        except ValueError as e:
            print(f"Error: {e}")
            return None
    def conversion_mass_to_milligrams(self):
        userinput = input("Enter unit(mm^2) to be converted to square meters (m^2): ")
        try:
            x = float(userinput)
            if x <= 0:
                raise ValueError("Unit entered cannot be equal to 0, please try again")
            else:
                m = ( x / 1000000)
                '''
                FULL FORMULA: mm^2 * (1/1000000)
                OR
                Area of mm²/1000000 
                '''
                print(f"Mass square meters: {m}")
                return m
        except ValueError as e:
            print(f"Error: {e}")
            return None

    def temperature_conversion(self):
        while True:
            user_input_unit = input("Enter unit K for Kelvin, C for Celsius, F for Fahrenheit: ").strip().lower()

            if user_input_unit in ['k', 'c', 'f']:
                user_input_temp = input(f"Enter temperature value in {user_input_unit.upper()}: ").strip()

                try:
                    temp_value = float(user_input_temp)

                    # Conversion Logic
                    if user_input_unit == 'f':
                        temperature_k = (temp_value - 32) * 5 / 9 + 273.15
                        temperature_f = (temp_value - 32) * 5 / 9
                        # Add Celsius and  Fahrenheit
                        print(f"The Temperature of {temp_value} F is {temperature_k} Kelvin")
                        print(f"The Temperature of {temp_value} F is {temperature_f} Celsius")
                    elif user_input_unit == 'c':
                        temperature_k = temp_value + 273.15
                        print(f"The Temperature of {temp_value} C is {temperature_k} Kelvin")

                    else:
                        temperature_k = temp_value
                        print(f"The Temperature of {temp_value} K is {temperature_k} Kelvin")
                    # Check for absolute zero
                    if temperature_k > 0:
                        print(f"Error: Temperature cannot be below absolute zero (0K). Did you mean {temp_value} if in Celsius, to be a negative value?")


                    return temperature_k

                except ValueError as e:


                    print("Invalid temperature value. Please enter a numeric value.")
            else:
                print("Invalid unit entered. Please enter K, C, or F.")

    def fluid_density(self):
        while True:
            user_input_fluid = input("Enter temperature (in Kelvin) for"
                                     " fluid density in kg/m3 solution: ").strip().lower()
            try:
                x = float(user_input_fluid)
                if user_input_fluid == 0:
                    raise ValueError("Invalid temperature entered."
                                     " Please enter a numeric value, and non absolute zero .")
                else:
                    fluid_density = 101.325/(287.05 * x )
                    print(f"Fluid density: {fluid_density}")
                    return fluid_density
            except ValueError as e:
                print(f"Error: {e}")
                return None
    def lift_force(self):
        while True:
            p = 1.22754  # air density (dry)
            A = .003336  # @ m^2
            user_input_lift_force_v = input("Enter velocity meters per second (m/s): ")
            user_input_lift_force_cl = input("Enter attack angle:  ")

            try:
                v = float(user_input_lift_force_v)
                cl = float(user_input_lift_force_cl)
                if user_input_lift_force_v == 0:
                    raise ValueError("Invalid temperature entered.")
                else:
                    FL = .5 * A * p * cl * v ** 2
                    print(f"lift force is ={FL}")
                    return FL
            except ValueError as e:
                print(f"Error: {e}")
                return None


    def options(self):
        while True:
            print_blues_clues(pyfiglet.figlet_format("Options Menu"))
            print_blues_clues("1. Convert mph to m/s")
            print("2. square millimeters (mm²) to square meters (m²)")
            print_blues_clues("3. Conversion Temperature (K,C,F) to Kelvin")
            print("4. Temperature (Kelvin) solution to Fluid density (kg/m3) ")
            print_blues_clues("5. Lift Force (c_L and V needed ONLY")
            print("6. Exit")
            print()
            choice = input("Enter your choice: ").strip()
            if choice == '1':
                self.conversion_velocity()
            elif choice == '2':
                self.conversion_mass_to_milligrams()
            elif choice == '3':
                self.temperature_conversion()
            elif choice == '4':
                self.fluid_density()
            elif choice == '5':
                self.lift_force()
            elif choice == '6':
                print("Exiting...")
                break
            else:
                print("Invalid choice, please try again")
if __name__ == "__main__":
    conversions = Conversions()
    conversions.options()




