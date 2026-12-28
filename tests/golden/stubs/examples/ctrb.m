function co = ctrb(A, B)
co = B;
for k = 2:size(A, 1)
  co = [B, A * co];
end
end
