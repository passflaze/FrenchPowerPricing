function prices = CallPricing(inputArg1,inputArg2)
%CALLPRICING fft pricing full engine for a specified cf in input

if CF=="IG"
    char_func = @(u) CF_DoubleIG();
end

alpha = CalculateShift(params); %should return the upper boundary /2 (so in between 0 and the pole)

%% whole FFT engine (to review)






prices = 0 ;



end