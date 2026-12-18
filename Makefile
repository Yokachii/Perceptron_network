cln : perceptron.o visu.o main.o dataset.o 
	gcc -O3 -Wall -Wextra -o perceptron perceptron.o main.o dataset.o visu.o raylib/src/libraylib.a -lm -framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL -framework QuartzCore
	
perceptron.o : ./src/perceptron.c ./include/perceptron.h ./include/dataset.h
	gcc -c -O3 -Wall -Wextra -o perceptron.o ./src/perceptron.c

visu.o : ./src/visu.c ./include/visu.h ./include/dataset.h
	gcc -c -O3 -Wall -Wextra -Iraylib/src -o visu.o ./src/visu.c 

dataset.o : ./src/dataset.c ./include/dataset.h ./include/perceptron.h
	gcc -c -O3 -Wall -Wextra -o dataset.o ./src/dataset.c

main.o : ./src/main.c ./include/dataset.h ./include/perceptron.h
	gcc -c -O3 -Wall -Wextra -o main.o ./src/main.c

clean : 
	rm -f *.o
	rm -f perceptron