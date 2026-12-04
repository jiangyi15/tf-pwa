for j in {1..10};
do
    cd .. && python gen_toy.py && cd fit_iter
    cd .. && python detector.py && cd fit_iter
    bash fit_iter.sh
    mkdir -p fit_results/${j}/
    cp final_params.json fit_results/${j}/
done
