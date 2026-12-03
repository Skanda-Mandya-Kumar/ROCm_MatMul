import csv, subprocess, sys
shapes=[(32,64,128),(127,129,65),(256,256,256),(128,768,768),(256,1024,768)]
writer=csv.writer(sys.stdout)
writer.writerow(["kernel","m","n","k","ms","tflops","pass"])
for shape in shapes:
    output=subprocess.check_output(["./build/matmul",*map(str,shape)],text=True)
    writer.writerows(list(csv.reader(output.splitlines()))[1:])
